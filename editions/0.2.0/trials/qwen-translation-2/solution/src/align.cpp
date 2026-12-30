// IBM1 EM + HMM Viterbi-EM word alignment. No gradient methods.
#include "common.h"
struct Sent { vector<uint32_t> s,t; };
int main(int argc,char**argv){
    if(argc<4){fprintf(stderr,"usage: align src tgt outprefix [niter]\n");return 1;}
    string srcfn=argv[1],tgtfn=argv[2],out=argv[3];
    int NITER=argc>4?atoi(argv[4]):5;
    auto slines=read_lines(srcfn), tlines=read_lines(tgtfn);
    if(slines.size()!=tlines.size()){fprintf(stderr,"line count mismatch\n");return 1;}
    Vocab sv,tv; vector<Sent> sents(slines.size());
    for(size_t k=0;k<slines.size();k++){
        auto ss=split_ws(slines[k]), tt=split_ws(tlines[k]);
        for(auto&w:ss) sents[k].s.push_back(sv.id(w));
        for(auto&w:tt) sents[k].t.push_back(tv.id(w));
    }
    size_t N=sents.size(); size_t Vf=sv.words.size(), Ve=tv.words.size();
    fprintf(stderr,"align: %zu sents Vf=%zu Ve=%zu\n",N,Vf,Ve);
    sv.save(out+".svocab"); tv.save(out+".tvocab");
    // cooccurrence counts
    FlatHash cooc; cooc.init(1<<25);
    for(auto&se:sents) for(uint32_t e:se.t) for(uint32_t f:se.s) cooc.add(((uint64_t)f<<32)|e,1);
    size_t P=cooc.sz; fprintf(stderr,"cooc pairs %zu\n",P);
    vector<uint64_t> pairkeys; pairkeys.reserve(P);
    for(size_t i=0;i<cooc.vals.size();i++) if(cooc.vals[i]!=UINT32_MAX) pairkeys.push_back(cooc.keys[i]);
    sort(pairkeys.begin(),pairkeys.end());
    FlatHash pidx; pidx.init(P+1);
    vector<uint32_t> pf(P),pe(P); vector<uint32_t> fstart(Vf+1,0);
    for(size_t i=0;i<P;i++){ pidx.set(pairkeys[i],(uint32_t)i); pf[i]=pairkeys[i]>>32; pe[i]=pairkeys[i]&0xffffffffULL; fstart[pf[i]+1]++; }
    for(size_t i=0;i<Vf;i++) fstart[i+1]+=fstart[i];
    // matrix of pair indices per (j,i)
    vector<size_t> off(N+1,0);
    for(size_t k=0;k<N;k++) off[k+1]=off[k]+sents[k].s.size()*sents[k].t.size();
    vector<uint32_t> mat(off[N]);
    for(size_t k=0;k<N;k++){ size_t base=off[k]; int I=sents[k].s.size(),J=sents[k].t.size();
        for(int j=0;j<J;j++){ uint32_t e=sents[k].t[j]; for(int i=0;i<I;i++) mat[base+j*I+i]=pidx.get(((uint64_t)sents[k].s[i]<<32)|e); } }
    vector<double> t(P), tnull(Ve), cnt(P), ncnt(Ve);
    // init from cooc MLE
    { vector<double> tot(Vf,0); for(size_t i=0;i<P;i++) tot[pf[i]]+=cooc.get(pairkeys[i]);
      for(size_t i=0;i<P;i++) t[i]=cooc.get(pairkeys[i])/tot[pf[i]];
      for(size_t e=0;e<Ve;e++) tnull[e]=1.0/Ve;
      cooc.keys.clear(); cooc.keys.shrink_to_fit(); cooc.vals.clear(); cooc.vals.shrink_to_fit(); }
    auto ibm1_iter=[&](){
        fill(cnt.begin(),cnt.end(),0.0); fill(ncnt.begin(),ncnt.end(),0.0);
        for(size_t k=0;k<N;k++){ int I=sents[k].s.size(),J=sents[k].t.size(); size_t base=off[k];
            for(int j=0;j<J;j++){ uint32_t e=sents[k].t[j]; double Z=tnull[e]; const uint32_t* m=&mat[base+j*I];
                for(int i=0;i<I;i++) Z+=t[m[i]];
                double inv=1.0/Z; ncnt[e]+=tnull[e]*inv;
                for(int i=0;i<I;i++){ double c=t[m[i]]*inv; cnt[m[i]]+=c; } } }
        for(size_t f=0;f<Vf;f++){ double s=0; for(size_t i=fstart[f];i<fstart[f+1];i++) s+=cnt[i]; double inv=1.0/(s+1e-12);
            for(size_t i=fstart[f];i<fstart[f+1];i++) t[i]=cnt[i]*inv; }
        double s=0; for(size_t e=0;e<Ve;e++) s+=ncnt[e]; double inv=1.0/(s+1e-12);
        for(size_t e=0;e<Ve;e++) tnull[e]=ncnt[e]*inv;
    };
    for(int it=0;it<NITER;it++){ ibm1_iter(); fprintf(stderr,"ibm1 iter %d done\n",it+1); }
    vector<double> t_ibm1=t;
    // HMM
    const int NB=6; double binp[NB]; for(int b=0;b<NB;b++) binp[b]=(1.0-0.2)/NB; double p0=0.2;
    vector<float> logt(P),lognull(Ve);
    auto upd_log=[&](){ for(size_t i=0;i<P;i++) logt[i]=log(max(t[i],1e-12)); for(size_t e=0;e<Ve;e++) lognull[e]=log(max(tnull[e],1e-12)); };
    vector<int> bp; vector<double> dp0,dp1,pmax,smax; vector<int> parg,sarg;
    vector<uint32_t> aln; // per sentence temp
    auto viterbi=[&](size_t kk,bool collect,vector<double>&tcnt,vector<double>&nc,vector<double>&bc,double&nulltrans,double&tottrans)->vector<int>{
        const Sent&se=sents[kk]; size_t mbase=off[kk];
        int I=se.s.size(),J=se.t.size();
        dp0.assign(I+1,0); dp1.assign(I+1,0);
        pmax.assign(I+2,-1e30); smax.assign(I+2,-1e30); parg.assign(I+2,0); sarg.assign(I+2,0);
        bp.assign((size_t)J*(I+1),0);
        double log_uni=log((1.0-p0)/max(I,1)), log_p0=log(max(p0,1e-9));
        double lb[NB]; for(int b=0;b<NB;b++) lb[b]=log(max(binp[b],1e-12));
        for(int i=1;i<=I;i++) dp0[i]=logt[0]; // placeholder
        for(int j=0;j<J;j++){
            uint32_t e=se.t[j];
            if(j==0){
                for(int i=1;i<=I;i++){ uint32_t idx=mat[mbase+i-1]; dp0[i]=logt[idx]+log_uni; }
                dp0[0]=lognull[e]+log_p0;
                continue;
            }
            // prefix/suffix max over dp0[1..I]
            double best=-1e30; int barg=1;
            for(int i=1;i<=I;i++){ if(dp0[i]>best){best=dp0[i];barg=i;} pmax[i]=best; parg[i]=barg; }
            best=-1e30; barg=I;
            for(int i=I;i>=1;i--){ if(dp0[i]>best){best=dp0[i];barg=i;} smax[i]=best; sarg[i]=barg; }
            double allmax=pmax[I]; int allarg=parg[I];
            double from_null=dp0[0]+log_uni;
            for(int i=1;i<=I;i++){
                uint32_t idx=mat[mbase+(size_t)j*I+i-1];
                double em=logt[idx];
                double bestv=from_null; int arg=0;
                if(i-1>=1){ double v=dp0[i-1]+lb[0]; if(v>bestv){bestv=v;arg=i-1;} }
                { double v=dp0[i]+lb[1]; if(v>bestv){bestv=v;arg=i;} }
                if(i+1<=I){ double v=dp0[i+1]+lb[2]; if(v>bestv){bestv=v;arg=i+1;} }
                if(i+2<=I){ double v=smax[i+2]+lb[3]-log(I-i-1); if(v>bestv){bestv=v;arg=sarg[i+2];} }
                if(i-2>=1){ double v=dp0[i-2]+lb[4]; if(v>bestv){bestv=v;arg=i-2;} }
                if(i-3>=1){ double v=pmax[i-3]+lb[5]-log(i-3); if(v>bestv){bestv=v;arg=parg[i-3];} }
                dp1[i]=em+bestv; bp[(size_t)j*(I+1)+i]=arg;
            }
            dp1[0]=lognull[e]+allmax+log_p0; bp[(size_t)j*(I+1)+0]=allarg;
            swap(dp0,dp1);
        }
        // traceback
        vector<int> a(J); int bi=0; double bv=-1e30;
        for(int i=0;i<=I;i++) if(dp0[i]>bv){bv=dp0[i];bi=i;}
        for(int j=J-1;j>=0;j--){ a[j]=bi; bi=bp[(size_t)j*(I+1)+bi]; }
        if(collect){
            for(int j=0;j<J;j++){
                int i=a[j]; uint32_t e=se.t[j];
                if(i>0){ uint32_t idx=mat[mbase+(size_t)j*I+i-1]; tcnt[idx]+=1.0; }
                else nc[e]+=1.0;
                if(j>0){ int p=a[j-1]; tottrans+=1.0;
                    if(p==0||i==0) nulltrans+=1.0;
                    else { int d=i-p; int b; if(d==1)b=0; else if(d==0)b=1; else if(d==-1)b=2; else if(d<=-2)b=3; else if(d==2)b=4; else b=5; bc[b]+=1.0; } }
            }
        }
        return a;
    };
    vector<double> tc(P),nc(Ve),bc(NB); double nulltrans=0,tottrans=0;
    for(int it=0;it<NITER;it++){
        upd_log();
        fill(tc.begin(),tc.end(),0.0); fill(nc.begin(),nc.end(),0.0); fill(bc.begin(),bc.end(),0.0); nulltrans=0; tottrans=0;
        for(size_t k=0;k<N;k++) viterbi(k,true,tc,nc,bc,nulltrans,tottrans);
        for(size_t f=0;f<Vf;f++){ double s=0; for(size_t i=fstart[f];i<fstart[f+1];i++) s+=tc[i];
            for(size_t i=fstart[f];i<fstart[f+1];i++) t[i]=(tc[i]+0.1*t_ibm1[i])/(s+0.1); }
        double s=0; for(size_t e=0;e<Ve;e++) s+=nc[e];
        for(size_t e=0;e<Ve;e++) tnull[e]=(nc[e]+1e-6)/(s+1e-6*Ve);
        double bs=0; for(int b=0;b<NB;b++) bs+=bc[b]+0.1;
        for(int b=0;b<NB;b++) binp[b]=(bc[b]+0.1)/bs*(1.0-p0);
        p0=(nulltrans+1.0)/(tottrans+2.0);
        fprintf(stderr,"hmm iter %d done p0=%.3f\n",it+1,p0);
    }
    upd_log();
    // final alignments + ttable output
    FILE* fa=fopen((out+".aln").c_str(),"w");
    for(size_t k=0;k<N;k++){ auto a=viterbi(k,false,tc,nc,bc,nulltrans,tottrans);
        int J=sents[k].t.size(); bool first=true;
        for(int j=0;j<J;j++) if(a[j]>0){ if(!first) fputc(' ',fa); fprintf(fa,"%d-%d",a[j]-1,j); first=false; }
        fputc('\n',fa); }
    fclose(fa);
    FILE* ft=fopen((out+".ttable").c_str(),"wb");
    uint32_t vf=Vf,ve=Ve; fwrite(&vf,4,1,ft); fwrite(&ve,4,1,ft);
    for(size_t f=0;f<Vf;f++){ uint32_t n=fstart[f+1]-fstart[f]; fwrite(&n,4,1,ft);
        for(size_t i=fstart[f];i<fstart[f+1];i++){ uint32_t e=pe[i]; float p=t[i]; fwrite(&e,4,1,ft); fwrite(&p,4,1,ft);} }
    fclose(ft);
    FILE* fn=fopen((out+".null").c_str(),"wb"); fwrite(&ve,4,1,fn); for(size_t e=0;e<Ve;e++){float p=tnull[e]; fwrite(&p,4,1,fn);} fclose(fn);
    fprintf(stderr,"align done\n");
    return 0;
}
