// Phrase extraction with grow-diag-final-and symmetrization, relative freq + lexical weights.
#include "common.h"
typedef unsigned __int128 u128;
static inline u128 pack_ids(const vector<uint32_t>& ids,int s,int len,int bits){ u128 k=0; for(int i=0;i<len;i++) k=(k<<bits)|ids[s+i]; return k;}
static inline void unpack_ids(u128 k,int len,int bits,uint32_t* out){ for(int i=len-1;i>=0;i--){ out[i]=k&((1u<<bits)-1); k>>=bits;} }
int main(int argc,char**argv){
    if(argc<8){fprintf(stderr,"usage: extract src tgt deen.aln ende.aln deen.ttable ende.ttable out [maxlen]\n");return 1;}
    string srcfn=argv[1],tgtfn=argv[2],a1fn=argv[3],a2fn=argv[4],t1fn=argv[5],t2fn=argv[6],out=argv[7];
    int MAXLEN=argc>8?atoi(argv[8]):7;
    Vocab sv,tv; sv.load("model/deen.svocab"); tv.load("model/deen.tvocab");
    auto slines=read_lines(srcfn),tlines=read_lines(tgtfn);
    size_t N=slines.size();
    vector<vector<uint32_t>> S(N),T(N);
    for(size_t k=0;k<N;k++){ for(auto&w:split_ws(slines[k])) S[k].push_back(sv.map.at(w)); for(auto&w:split_ws(tlines[k])) T[k].push_back(tv.map.at(w)); }
    auto read_aln=[&](const string&fn,bool flip){
        vector<vector<pair<int,int>>> A(N); auto ls=read_lines(fn);
        for(size_t k=0;k<N;k++) for(auto&tok:split_ws(ls[k])){ int a,b; sscanf(tok.c_str(),"%d-%d",&a,&b); if(flip) A[k].push_back({b,a}); else A[k].push_back({a,b}); }
        return A;
    };
    auto A1=read_aln(a1fn,false), A2=read_aln(a2fn,true);
    fprintf(stderr,"extract: loaded %zu sents\n",N);
    // t-tables for lexical weights
    auto load_tt=[&](const string&fn,FlatHash&tab,vector<float>&nullp){
        FILE* f=fopen(fn.c_str(),"rb"); uint32_t vf,ve; fread(&vf,4,1,f); fread(&ve,4,1,f);
        tab.init(1<<24); nullp.resize(ve);
        for(uint32_t ff=0;ff<vf;ff++){ uint32_t n; fread(&n,4,1,f); for(uint32_t i=0;i<n;i++){ uint32_t e; float p; fread(&e,4,1,f); fread(&p,4,1,f); tab.set(((uint64_t)ff<<32)|e,*(uint32_t*)&p);} }
        fclose(f);
        string nf=fn.substr(0,fn.size()-7)+".null"; // replace .ttable
        FILE* g=fopen(nf.c_str(),"rb"); uint32_t ve2; fread(&ve2,4,1,g); fread(nullp.data(),4,ve,g); fclose(g);
    };
    FlatHash ttEF,ttFE; vector<float> nullEF,nullFE;
    load_tt(t1fn,ttEF,nullEF); load_tt(t2fn,ttFE,nullFE);
    fprintf(stderr,"ttables loaded\n");
    // phrase pair counting
    FlatHash pairs; pairs.init(1<<25);
    vector<u128> spack,tpack; vector<uint64_t> masks; vector<uint32_t> cnts; vector<uint8_t> slens,tlens;
    vector<uint64_t> srchashes,tgthashes;
    auto get_unpack=[&](uint32_t v)->float{ float f; memcpy(&f,&v,4); return f;};
    for(size_t k=0;k<N;k++){
        int I=S[k].size(),J=T[k].size();
        // symmetrize grow-diag-final-and
        vector<vector<int>> s2t(I),t2s(J);
        vector<uint8_t> inA((I+1)*(J+1),0);
        auto idx=[&](int i,int j){return i*(J+1)+j;};
        vector<uint8_t> uni((I+1)*(J+1),0);
        for(auto&p:A1[k]) uni[idx(p.first,p.second)]|=1;
        for(auto&p:A2[k]) uni[idx(p.first,p.second)]|=2;
        for(int i=0;i<I;i++) for(int j=0;j<J;j++) if(uni[idx(i,j)]==3) inA[idx(i,j)]=1;
        auto aligned_s=[&](int i){ for(int j=0;j<J;j++) if(inA[idx(i,j)]) return true; return false;};
        auto aligned_t=[&](int j){ for(int i=0;i<I;i++) if(inA[idx(i,j)]) return true; return false;};
        vector<uint8_t> sa(I,0),ta(J,0);
        for(int i=0;i<I;i++) sa[i]=aligned_s(i);
        for(int j=0;j<J;j++) ta[j]=aligned_t(j);
        int nb[8][2]={{0,1},{0,-1},{1,0},{-1,0},{1,1},{1,-1},{-1,1},{-1,-1}};
        bool changed=true;
        while(changed){ changed=false;
            for(int i=0;i<I;i++) for(int j=0;j<J;j++){
                if(!uni[idx(i,j)]||inA[idx(i,j)]) continue;
                if(sa[i]&&ta[j]) continue;
                bool near=false;
                for(auto&d:nb){ int ni=i+d[0],nj=j+d[1]; if(ni>=0&&ni<I&&nj>=0&&nj<J&&inA[idx(ni,nj)]){near=true;break;} }
                if(near){ inA[idx(i,j)]=1; sa[i]=1; ta[j]=1; changed=true; }
            }
        }
        for(int i=0;i<I;i++) for(int j=0;j<J;j++) if(uni[idx(i,j)]&&!inA[idx(i,j)]&&(!sa[i]||!ta[j])){ inA[idx(i,j)]=1; sa[i]=1; ta[j]=1; }
        for(int i=0;i<I;i++) for(int j=0;j<J;j++) if(inA[idx(i,j)]){ s2t[i].push_back(j); t2s[j].push_back(i);}
        // extraction
        vector<int> minj(I,J+1),maxj(I,-1),mini(J,I+1),maxi(J,-1);
        for(int i=0;i<I;i++) for(int j:s2t[i]){ minj[i]=min(minj[i],j); maxj[i]=max(maxj[i],j);}
        for(int j=0;j<J;j++) for(int i:t2s[j]){ mini[j]=min(mini[j],i); maxi[j]=max(maxi[j],i);}
        for(int s1=0;s1<I;s1++){
            int tmin=J+1,tmax=-1;
            for(int s2=s1;s2<min(I,s1+MAXLEN);s2++){
                tmin=min(tmin,minj[s2]); tmax=max(tmax,maxj[s2]);
                if(tmax<0) continue;
                bool ok=true;
                for(int j=tmin;j<=tmax;j++) if(mini[j]<s1||maxi[j]>s2){ok=false;break;}
                if(!ok) continue;
                int span_minj=J+1,span_maxj=-1;
                for(int i=s1;i<=s2;i++){ span_minj=min(span_minj,minj[i]); span_maxj=max(span_maxj,maxj[i]);}
                for(int t1=tmin;t1<=tmax;t1++){
                    for(int t2=t1;t2<=min(tmax,t1+MAXLEN-1);t2++){
                        if(t1>span_minj||t2<span_maxj) continue;
                        bool ok2=true;
                        for(int j=t1;j<=t2;j++) if(mini[j]<s1||maxi[j]>s2){ok2=false;break;}
                        if(!ok2) continue;
                        int sl=s2-s1+1,tl=t2-t1+1;
                        uint64_t sh=seq_hash(S[k].data()+s1,sl), th=seq_hash(T[k].data()+t1,tl);
                        uint64_t key=sh*0x9e3779b97f4a7c15ULL ^ (th+0x165667b19e3779f9ULL);
                        uint32_t* slot=pairs.slot(key);
                        uint32_t pi;
                        if(*slot==UINT32_MAX){
                            pi=cnts.size(); *slot=pi;
                            spack.push_back(pack_ids(S[k],s1,sl,17)); tpack.push_back(pack_ids(T[k],t1,tl,16));
                            slens.push_back(sl); tlens.push_back(tl); cnts.push_back(1);
                            srchashes.push_back(sh); tgthashes.push_back(th);
                            uint64_t m=0;
                            for(int i=s1;i<=s2;i++) for(int j:s2t[i]) if(j>=t1&&j<=t2) m|=1ULL<<((i-s1)*7+(j-t1));
                            masks.push_back(m);
                        } else { pi=*slot; cnts[pi]++; }
                    }
                }
            }
        }
        if(k%20000==0) fprintf(stderr,"sent %zu pairs %zu\n",k,cnts.size());
    }
    size_t P=cnts.size(); fprintf(stderr,"unique phrase pairs %zu\n",P);
    // totals
    FlatHash stot,ttot; stot.init(P/2+1); ttot.init(P/2+1);
    for(size_t i=0;i<P;i++){ stot.add(srchashes[i],cnts[i]); ttot.add(tgthashes[i],cnts[i]); }
    // lexical weights + features, group by source
    vector<uint32_t> order(P); iota(order.begin(),order.end(),0);
    sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b){ if(srchashes[a]!=srchashes[b]) return srchashes[a]<srchashes[b]; return cnts[a]>cnts[b];});
    FILE* fo=fopen(out.c_str(),"wb");
    uint64_t ng=0; // count groups later; write placeholder
    fwrite(&ng,8,1,fo);
    uint32_t sids[8],tids[8];
    size_t pos=0; uint64_t total_opts=0;
    while(pos<P){
        size_t end=pos; uint64_t sh=srchashes[order[pos]];
        while(end<P&&srchashes[order[end]]==sh) end++;
        size_t nopt=min<size_t>(end-pos,20);
        fwrite(&sh,8,1,fo); uint32_t no=nopt; fwrite(&no,4,1,fo);
        double st=stot.get(sh);
        for(size_t o=pos;o<pos+nopt;o++){
            uint32_t pi=order[o]; int sl=slens[pi],tl=tlens[pi];
            unpack_ids(spack[pi],sl,17,sids); unpack_ids(tpack[pi],tl,16,tids);
            uint64_t m=masks[pi];
            double lef=0,lfe=0;
            for(int j=0;j<tl;j++){
                double sum=0; int n=0;
                for(int i=0;i<sl;i++) if(m&(1ULL<<(i*7+j))){ uint32_t v=ttEF.get(((uint64_t)sids[i]<<32)|tids[j]); if(v!=UINT32_MAX){sum+=get_unpack(v);n++;} }
                double p=n?sum/n:nullEF[tids[j]];
                lef+=log(max(p,1e-12));
            }
            for(int i=0;i<sl;i++){
                double sum=0; int n=0;
                for(int j=0;j<tl;j++) if(m&(1ULL<<(i*7+j))){ uint32_t v=ttFE.get(((uint64_t)tids[j]<<32)|sids[i]); if(v!=UINT32_MAX){sum+=get_unpack(v);n++;} }
                double p=n?sum/n:nullFE[sids[i]];
                lfe+=log(max(p,1e-12));
            }
            double tt=ttot.get(tgthashes[pi]);
            float feats[5]={(float)log(cnts[pi]/st),(float)log(cnts[pi]/tt),(float)lef,(float)lfe,(float)log((double)cnts[pi])};
            uint8_t tl8=tl; fwrite(&tl8,1,1,fo); fwrite(tids,4,tl,fo); fwrite(feats,4,5,fo);
            total_opts++;
        }
        ng++; pos=end;
    }
    fseek(fo,0,SEEK_SET); fwrite(&ng,8,1,fo); fclose(fo);
    fprintf(stderr,"extract done: %llu groups %llu opts\n",(unsigned long long)ng,(unsigned long long)total_opts);
    return 0;
}
