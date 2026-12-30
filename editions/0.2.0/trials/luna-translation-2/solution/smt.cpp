#include <bits/stdc++.h>
#include <execinfo.h>
using namespace std;
static volatile sig_atomic_t g_row=0;

static uint64_t packpair(uint32_t a,uint32_t b){ return (uint64_t(a)<<32)|b; }
static string seqkey(const vector<int>& v){
    string s(v.size()*4,'\0');
    for(size_t i=0;i<v.size();++i){ uint32_t x=(uint32_t)v[i]; memcpy(&s[4*i],&x,4); }
    return s;
}
static vector<int> parse_ids(const string& line, unordered_map<string,int>& mp, bool add, vector<string>* words=nullptr){
    vector<int> v; size_t i=0,n=line.size();
    while(i<n){ while(i<n && isspace((unsigned char)line[i])) ++i; if(i>=n) break; size_t j=i; while(j<n && !isspace((unsigned char)line[j])) ++j; string w=line.substr(i,j-i); auto it=mp.find(w); int id;
        if(it==mp.end()){ if(!add){ id=0; } else { id=(int)mp.size()+1; mp.emplace(w,id); if(words){ if(words->size()<(size_t)id) words->resize(id); (*words)[id-1]=w; } } }
        else id=it->second; v.push_back(id); i=j;
    }
    return v;
}
struct Sentence { vector<int> s,t; vector<pair<int,int>> su,tu; };
static vector<pair<int,int>> uniqfreq(const vector<int>& v){
    vector<int> z=v; sort(z.begin(),z.end()); vector<pair<int,int>> r;
    for(int x:z){ if(r.empty()||r.back().first!=x) r.push_back({x,1}); else ++r.back().second; }
    return r;
}

struct FlatIndex {
    vector<uint64_t> k; vector<uint32_t> v; size_t mask=0;
    static uint64_t mix(uint64_t x){ x += 0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31); }
    void build(const vector<uint64_t>& keys){
        size_t cap=1; while(cap < keys.size()*1.5+8) cap<<=1; k.assign(cap,0); v.assign(cap,0); mask=cap-1;
        for(uint32_t i=0;i<keys.size();++i){ uint64_t key=keys[i]; size_t p=mix(key)&mask; while(k[p]) p=(p+1)&mask; k[p]=key; v[p]=i; }
    }
    inline uint32_t find(uint64_t key) const {
        if(!mask && k.empty()) return UINT32_MAX;
        size_t p=mix(key)&mask;
        while(k[p]){ if(k[p]==key) return v[p]; p=(p+1)&mask; }
        return UINT32_MAX;
    }
};
struct LexModel {
    vector<uint64_t> keys; vector<double> prob; vector<uint32_t> rowStart; FlatIndex index;
    int ns=0,nt=0;
    double get(int s,int t) const { uint32_t i=index.find(packpair((uint32_t)s,(uint32_t)t)); return i==UINT32_MAX?1e-12:prob[i]; }
    vector<pair<int,double>> top(int s,int k) const {
        vector<pair<int,double>> a; if(s<0||s+1>=(int)rowStart.size()) return a;
        for(uint32_t i=rowStart[s];i<rowStart[s+1];++i){ int t=(int)(uint32_t)keys[i]; if(t>0) a.push_back({t,prob[i]}); }
        if(a.size()>(size_t)k){ nth_element(a.begin(),a.begin()+k,a.end(),[](auto&x,auto&y){return x.second>y.second;}); a.resize(k); }
        sort(a.begin(),a.end(),[](auto&x,auto&y){return x.second>y.second;}); return a;
    }
};
static LexModel train_lex(const vector<Sentence>& data, bool reverse, int ns, int nt, int iters, const string& name){
    vector<uint64_t> keys; keys.reserve(data.size()*220);
    for(const auto& q:data){ const auto& a=reverse?q.tu:q.su; const auto& b=reverse?q.su:q.tu;
        vector<int> us; us.reserve(a.size()); for(auto x:a) us.push_back(x.first);
        vector<int> ut; ut.reserve(b.size()); for(auto x:b) ut.push_back(x.first);
        for(int y:ut){ keys.push_back(packpair(0,y)); for(int x:us) keys.push_back(packpair(x,y)); }
    }
    sort(keys.begin(),keys.end()); keys.erase(unique(keys.begin(),keys.end()),keys.end());
    LexModel m; m.ns=ns; m.nt=nt; m.keys=move(keys); m.prob.resize(m.keys.size()); m.rowStart.assign(ns+2,0);
    for(auto k:m.keys) { uint32_t s=k>>32; if(s+1<m.rowStart.size()) ++m.rowStart[s+1]; }
    for(size_t i=1;i<m.rowStart.size();++i) m.rowStart[i]+=m.rowStart[i-1];
    m.index.build(m.keys);
    for(uint32_t s=0;s+1<m.rowStart.size();++s){ uint32_t lo=m.rowStart[s],hi=m.rowStart[s+1]; double z=max<uint32_t>(1,hi-lo); for(uint32_t i=lo;i<hi;++i)m.prob[i]=1.0/z; }
    vector<double> cnt(m.keys.size());
    for(int it=0;it<iters;++it){ fill(cnt.begin(),cnt.end(),0.0);
        for(const auto& q:data){ const auto& a=reverse?q.tu:q.su; const auto& b=reverse?q.su:q.tu;
            for(auto yy:b){ double den=m.get(0,yy.first); for(auto xx:a){ den += xx.second*m.get(xx.first,yy.first); }
                if(den<=0) continue; double scale=yy.second/den; uint32_t iz=m.index.find(packpair(0,(uint32_t)yy.first)); if(iz!=UINT32_MAX)cnt[iz]+=scale*m.get(0,yy.first);
                for(auto xx:a){ uint32_t ix=m.index.find(packpair((uint32_t)xx.first,(uint32_t)yy.first)); if(ix!=UINT32_MAX)cnt[ix]+=scale*xx.second*m.prob[ix]; }
            }
        }
        for(uint32_t s=0;s+1<m.rowStart.size();++s){ uint32_t lo=m.rowStart[s],hi=m.rowStart[s+1]; double z=0; for(uint32_t i=lo;i<hi;++i)z+=cnt[i]; if(z>0)for(uint32_t i=lo;i<hi;++i)m.prob[i]=cnt[i]/z; }
        cerr<<name<<" IBM1 iteration "<<(it+1)<<" complete\n";
    }
    return m;
}

struct PositionModel {
    int maxS=0,maxT=0,stride=1; vector<vector<double>> q;
    int idx(int l,int m) const { return l*stride+m; }
    double get(int l,int m,int j,int i) const {
        if(l<0||m<1||j<0||j>=m||i<0||i>l||m>=stride||idx(l,m)<0||idx(l,m)>=(int)q.size()) return 1.0/(l+1.0);
        const auto& a=q[idx(l,m)]; if(a.empty())return 1.0/(l+1.0);
        return a[(size_t)j*(l+1)+i];
    }
};
static PositionModel train_pos(LexModel& lex,const vector<Sentence>& data,bool reverse,int iters,const string& name){
    PositionModel p; for(const auto& s:data){int l=reverse?s.t.size():s.s.size(),m=reverse?s.s.size():s.t.size();p.maxS=max(p.maxS,l);p.maxT=max(p.maxT,m);} p.stride=p.maxT+1;p.q.resize((p.maxS+1)*p.stride);
    for(const auto& s:data){int l=reverse?s.t.size():s.s.size(),m=reverse?s.s.size():s.t.size();auto& a=p.q[p.idx(l,m)];if(!a.empty())continue;a.resize((size_t)m*(l+1));for(int j=0;j<m;++j){double sum=0;for(int i=0;i<=l;++i){double z;if(i==0)z=.12;else {double d=fabs((i-.5)/max(1,l)-(j+.5)/max(1,m));z=exp(-4.0*d);}a[(size_t)j*(l+1)+i]=z;sum+=z;}for(int i=0;i<=l;++i)a[(size_t)j*(l+1)+i]/=sum;}}
    vector<double> lc(lex.prob.size());
    for(int it=0;it<iters;++it){fill(lc.begin(),lc.end(),0.0);vector<vector<double>> qc(p.q.size());for(size_t z=0;z<p.q.size();++z)if(!p.q[z].empty())qc[z].assign(p.q[z].size(),0.0);
        for(const auto& s:data){const vector<int>& src=reverse?s.t:s.s;const vector<int>& trg=reverse?s.s:s.t;int l=src.size(),m=trg.size();int qi=p.idx(l,m);const auto& qv=p.q[qi];auto& qcnt=qc[qi];
            for(int j=0;j<m;++j){int w=trg[j];size_t base=(size_t)j*(l+1);double den=qv[base]*lex.get(0,w);for(int i=1;i<=l;++i)den+=qv[base+i]*lex.get(src[i-1],w);if(den<=0)continue;
                double x=qv[base]*lex.get(0,w)/den;uint32_t ix=lex.index.find(packpair(0,(uint32_t)w));if(ix!=UINT32_MAX){lc[ix]+=x;qcnt[base]+=x;}
                for(int i=1;i<=l;++i){x=qv[base+i]*lex.get(src[i-1],w)/den;ix=lex.index.find(packpair((uint32_t)src[i-1],(uint32_t)w));if(ix!=UINT32_MAX){lc[ix]+=x;qcnt[base+i]+=x;}}
            }
        }
        for(uint32_t src=0;src+1<lex.rowStart.size();++src){uint32_t lo=lex.rowStart[src],hi=lex.rowStart[src+1];double z=0;for(uint32_t i=lo;i<hi;++i)z+=lc[i];if(z>0)for(uint32_t i=lo;i<hi;++i)lex.prob[i]=lc[i]/z;}
        for(size_t z=0;z<p.q.size();++z)if(!p.q[z].empty()){int l=(int)(z/p.stride),m=(int)(z%p.stride);for(int j=0;j<m;++j){size_t base=(size_t)j*(l+1);double sum=0;for(int i=0;i<=l;++i)sum+=qc[z][base+i];if(sum>0)for(int i=0;i<=l;++i)p.q[z][base+i]=qc[z][base+i]/sum;}}
        cerr<<name<<" IBM2 iteration "<<(it+1)<<" complete\n";
    }
    return p;
}

struct Lm {
    unordered_map<uint64_t,uint32_t> c2,c3,c4;
    unordered_map<uint64_t,uint32_t> cont3,den3,typ3,cont2,den2,typ2,cont1;
    unordered_map<uint64_t,uint32_t> raw3,raw2; // same data used for denominators
    uint32_t total2=1; uint16_t bos=0,eos=0; double D=0.75;
    static uint64_t k2(uint32_t a,uint32_t b){return (uint64_t(a)<<16)|b;}
    static uint64_t k3(uint32_t a,uint32_t b,uint32_t c){return (uint64_t(a)<<32)|(uint64_t(b)<<16)|c;}
    static uint64_t k4(uint32_t a,uint32_t b,uint32_t c,uint32_t d){return (uint64_t(a)<<48)|(uint64_t(b)<<32)|(uint64_t(c)<<16)|d;}
    void train(const vector<Sentence>& data, uint16_t b, uint16_t e){
        bos=b;eos=e; c2.reserve(1800000); c3.reserve(2500000); c4.reserve(3000000);
        for(const auto& q:data){ vector<uint16_t> x; x.reserve(q.t.size()+4); x.push_back(bos);x.push_back(bos);x.push_back(bos); for(int w:q.t)x.push_back((uint16_t)w); x.push_back(eos);
            for(size_t i=1;i<x.size();++i) ++c2[k2(x[i-1],x[i])];
            for(size_t i=2;i<x.size();++i) ++c3[k3(x[i-2],x[i-1],x[i])];
            for(size_t i=3;i<x.size();++i) ++c4[k4(x[i-3],x[i-2],x[i-1],x[i])];
        }
        raw3=c3; raw2=c2; total2=(uint32_t)c2.size();
        vector<uint64_t> pairs; pairs.reserve(c4.size());
        for(auto &z:c4){uint64_t k=z.first; uint16_t prev=k>>48; uint64_t tri=k&0x0000ffffffffffffULL; pairs.push_back((tri<<16)|prev);}
        sort(pairs.begin(),pairs.end()); pairs.erase(unique(pairs.begin(),pairs.end()),pairs.end());
        for(size_t i=0;i<pairs.size();){ uint64_t tri=pairs[i]>>16; size_t j=i+1; while(j<pairs.size()&&(pairs[j]>>16)==tri)++j; cont3[tri]=(uint32_t)(j-i); uint64_t hist=tri>>16; den3[hist]+=(uint32_t)(j-i); typ3[hist]++; i=j; }
        pairs.clear(); pairs.reserve(c3.size());
        for(auto &z:c3){uint64_t k=z.first; uint16_t prev=k>>32; uint64_t bi=k&0xffffffffULL; pairs.push_back((bi<<16)|prev);}
        sort(pairs.begin(),pairs.end()); pairs.erase(unique(pairs.begin(),pairs.end()),pairs.end());
        for(size_t i=0;i<pairs.size();){ uint64_t bi=pairs[i]>>16; size_t j=i+1; while(j<pairs.size()&&(pairs[j]>>16)==bi)++j; cont2[bi]=(uint32_t)(j-i); uint64_t hist=bi>>16; den2[hist]+=(uint32_t)(j-i); typ2[hist]++; i=j; }
        pairs.clear(); pairs.reserve(c2.size());
        for(auto &z:c2){uint64_t k=z.first; uint16_t prev=k>>16, w=k&65535; pairs.push_back((uint64_t(w)<<16)|prev);}
        sort(pairs.begin(),pairs.end()); pairs.erase(unique(pairs.begin(),pairs.end()),pairs.end());
        for(size_t i=0;i<pairs.size();){ uint64_t w=pairs[i]>>16; size_t j=i+1; while(j<pairs.size()&&(pairs[j]>>16)==w)++j; cont1[w]=(uint32_t)(j-i); i=j; }
        cerr<<"LM ngrams "<<c2.size()<<" "<<c3.size()<<" "<<c4.size()<<"\n";
    }
    double p1(uint32_t w) const { auto it=cont1.find(w); return (it==cont1.end()?0.1:double(it->second))/max<uint32_t>(1,total2); }
    double p2(uint32_t h,uint32_t w) const { uint64_t k=k2(h,w); auto a=cont2.find(k); if(a==cont2.end())return p1(w); auto d=den2.find(h); if(d==den2.end()||!d->second)return p1(w); uint32_t denom=d->second; uint32_t ty=typ2.at(h); double low=p1(w); return max(0.0,(double(a->second)-D)/denom)+(D*ty/denom)*low; }
    double p3(uint32_t h1,uint32_t h2,uint32_t w) const { uint64_t k=k3(h1,h2,w); auto a=cont3.find(k); uint64_t hist=k2(h1,h2); auto d=den3.find(hist); if(a==cont3.end()||d==den3.end()||!d->second)return p2(h2,w); uint32_t denom=d->second; uint32_t ty=typ3.at(hist); return max(0.0,(double(a->second)-D)/denom)+(D*ty/denom)*p2(h2,w); }
    double prob(uint32_t h1,uint32_t h2,uint32_t h3,uint32_t w) const {
        uint64_t k=k4(h1,h2,h3,w); auto a=c4.find(k); uint64_t hist=k3(h1,h2,h3); auto d=raw3.find(hist); if(a==c4.end()||d==raw3.end()||!d->second)return p3(h2,h3,w); uint32_t ty=0;
        // Distinct fourth words after this trigram are counted from the raw 4-gram table.
        // Cache-free scan is too costly; approximate N1+ by at least one, using distinct stored keys only for misses below.
        // For observed histories, use a compact count built lazily is not safe in const queries.
        static thread_local unordered_map<uint64_t,uint32_t> type4; static thread_local bool ready=false;
        if(!ready){ type4.clear();type4.reserve(c3.size()); for(auto &z:c4) ++type4[z.first>>16]; ready=true; }
        auto ti=type4.find(hist); ty=ti==type4.end()?1:ti->second;
        return max(0.0,(double(a->second)-D)/d->second)+(D*ty/d->second)*p3(h2,h3,w);
    }
    double logp(uint32_t a,uint32_t b,uint32_t c,uint32_t w)const{return log(max(1e-12,prob(a,b,c,w)));}
};

struct Occ { uint64_t key; float lf,lr; };
struct PhraseOption { uint32_t tid; float pf,pr,lf,lr; uint32_t cnt; };
struct PhraseTable {
    unordered_map<string,uint32_t> srcMap;
    vector<vector<int>> targetSeq;
    vector<vector<PhraseOption>> opts;
};
static double lex_phrase_f(const LexModel& fwd,const vector<int>& s,const vector<int>& t,const vector<pair<int,int>>& links,int si,int sj,int ti,int tj){
    double z=0; for(int j=ti;j<=tj;++j){ double sum=0; int n=0; for(auto p:links) if(p.second==j && p.first>=si && p.first<=sj){sum+=fwd.get(s[p.first],t[j]);++n;} if(!n)sum=fwd.get(0,t[j]); else sum/=n; z+=log(max(1e-12,sum)); } return z;
}
static double lex_phrase_r(const LexModel& rev,const vector<int>& s,const vector<int>& t,const vector<pair<int,int>>& links,int si,int sj,int ti,int tj){
    double z=0; for(int i=si;i<=sj;++i){ double sum=0; int n=0; for(auto p:links) if(p.first==i && p.second>=ti && p.second<=tj){sum+=rev.get(t[p.second],s[i]);++n;} if(!n)sum=rev.get(0,s[i]); else sum/=n; z+=log(max(1e-12,sum)); } return z;
}
static PhraseTable extract_phrases(const vector<Sentence>& data,const LexModel& fwd,const LexModel& rev,const PositionModel& fp,const PositionModel& rp,int maxlen){
    PhraseTable pt; unordered_map<string,uint32_t> tgtMap; vector<Occ> occ; occ.reserve(data.size()*90);
    auto intern=[&](unordered_map<string,uint32_t>& mp,vector<vector<int>>* arr,const vector<int>& v)->uint32_t{ string k=seqkey(v); auto it=mp.find(k); if(it!=mp.end())return it->second; uint32_t id=(uint32_t)mp.size(); mp.emplace(k,id); if(arr){ if(arr->size()<=id)arr->resize(id+1); (*arr)[id]=v; } return id; };
    for(const auto& q:data){ const auto& s=q.s; const auto& t=q.t; int ns=s.size(),nt=t.size(); if(!ns||!nt)continue; vector<pair<int,int>> links;
        // Directional IBM-1 best links, with a mild relative-position tie-break.
        for(int j=0;j<nt;++j){ int bi=-1; double bv=fwd.get(0,t[j])*fp.get(ns,nt,j,0); for(int i=0;i<ns;++i){double v=fwd.get(s[i],t[j])*fp.get(ns,nt,j,i+1);if(v>bv){bv=v;bi=i;}} if(bi>=0)links.push_back({bi,j}); }
        vector<pair<int,int>> revlinks; for(int i=0;i<ns;++i){int bj=-1;double bv=rev.get(0,s[i])*rp.get(nt,ns,i,0);for(int j=0;j<nt;++j){double v=rev.get(t[j],s[i])*rp.get(nt,ns,i,j+1);if(v>bv){bv=v;bj=j;}}if(bj>=0)revlinks.push_back({i,bj});}
        set<pair<int,int>> aa(links.begin(),links.end()), bb(revlinks.begin(),revlinks.end()), un;
        set_intersection(aa.begin(),aa.end(),bb.begin(),bb.end(),inserter(un,un.begin()));
        set<pair<int,int>> uni=aa; uni.insert(bb.begin(),bb.end());
        bool changed=true; while(changed){changed=false; vector<pair<int,int>> cur(un.begin(),un.end()); for(auto p:cur) for(int di=-1;di<=1;++di)for(int dj=-1;dj<=1;++dj){if(!di&&!dj)continue;pair<int,int> z={p.first+di,p.second+dj}; if(z.first<0||z.first>=ns||z.second<0||z.second>=nt||!uni.count(z)||un.count(z))continue; bool fs=false,ft=false;for(auto a:un){if(a.first==z.first)fs=true;if(a.second==z.second)ft=true;}if(!fs||!ft){un.insert(z);changed=true;}} }
        // Grow-diag-final: admit any remaining union link if at least one endpoint is free.
        vector<pair<int,int>> cand(uni.begin(),uni.end()); for(auto z:cand){if(un.count(z))continue;bool fs=false,ft=false;for(auto a:un){if(a.first==z.first)fs=true;if(a.second==z.second)ft=true;}if(!fs||!ft)un.insert(z);}
        links.assign(un.begin(),un.end()); if(links.empty())continue;
        vector<int> amin(ns,nt),amax(ns,-1); for(auto p:links){amin[p.first]=min(amin[p.first],p.second);amax[p.first]=max(amax[p.first],p.second);}
        vector<int> linksT(nt,0), linkCountS(ns,0),linkCountT(nt,0); vector<double> sumT(nt,0.0),sumS(ns,0.0);
        for(auto p:links){++linksT[p.second];++linkCountS[p.first];++linkCountT[p.second];sumT[p.second]+=fwd.get(s[p.first],t[p.second]);sumS[p.first]+=rev.get(t[p.second],s[p.first]);}
        vector<double> preT(nt+1,0.0),preS(ns+1,0.0); for(int z=0;z<nt;++z){double av=linkCountT[z]?sumT[z]/linkCountT[z]:fwd.get(0,t[z]);preT[z+1]=preT[z]+log(max(1e-12,av));} for(int z=0;z<ns;++z){double av=linkCountS[z]?sumS[z]/linkCountS[z]:rev.get(0,s[z]);preS[z+1]=preS[z]+log(max(1e-12,av));}
        for(int i=0;i<ns;++i){ if(amax[i]<0)continue; int mn=nt,mx=-1; for(int j=i;j<ns && j-i+1<=maxlen;++j){ if(amax[j]>=0){mn=min(mn,amin[j]);mx=max(mx,amax[j]);} if(mx<0)continue; bool consistent=true; for(auto p:links) if((p.second>=mn&&p.second<=mx)&&(p.first<i||p.first>j)){consistent=false;break;} if(!consistent)continue;
                int lo=mn; while(lo>0 && linksT[lo-1]==0 && mx-lo+1<maxlen)--lo;
                int hi=mx; while(hi+1<nt && linksT[hi+1]==0 && hi-lo+1<maxlen)++hi;
                for(int a=lo;a<=mn;++a){ if(a<mn && linksT[a]!=0)continue; for(int b=mx;b<=hi;++b){ if(b>mx && linksT[b]!=0)break; if(b-a+1>maxlen)continue; vector<int> sv(s.begin()+i,s.begin()+j+1),tv(t.begin()+a,t.begin()+b+1);uint32_t sid=intern(pt.srcMap,nullptr,sv),tid=intern(tgtMap,&pt.targetSeq,tv);double lf=preT[b+1]-preT[a],lr=preS[j+1]-preS[i];occ.push_back({(uint64_t(sid)<<32)|tid,(float)lf,(float)lr}); } }
            }
        }
    }
    cerr<<"phrase occurrences "<<occ.size()<<" source phrases "<<pt.srcMap.size()<<" target phrases "<<pt.targetSeq.size()<<"\n";
    sort(occ.begin(),occ.end(),[](const Occ&a,const Occ&b){return a.key<b.key;});
    vector<uint64_t> srcTotal(pt.srcMap.size()),tgtTotal(pt.targetSeq.size()); vector<vector<PhraseOption>> options(pt.srcMap.size());
    for(size_t i=0;i<occ.size();){size_t j=i+1;double lf=occ[i].lf,lr=occ[i].lr;while(j<occ.size()&&occ[j].key==occ[i].key){lf+=occ[j].lf;lr+=occ[j].lr;++j;}uint32_t sid=occ[i].key>>32,tid=(uint32_t)occ[i].key,cnt=j-i;srcTotal[sid]+=cnt;tgtTotal[tid]+=cnt; options[sid].push_back({tid,0,0,(float)(lf/cnt),(float)(lr/cnt),cnt});i=j;}
    for(uint32_t s=0;s<options.size();++s){auto &v=options[s];for(auto &o:v){o.pf=log((double)o.cnt/max<uint64_t>(1,srcTotal[s]));o.pr=log((double)o.cnt/max<uint64_t>(1,tgtTotal[o.tid]));}
        auto rank=[](const PhraseOption&a,const PhraseOption&b){double x=.45*a.pf+.18*a.pr+.22*a.lf+.15*a.lr;double y=.45*b.pf+.18*b.pr+.22*b.lf+.15*b.lr;return x>y;};
        if(v.size()>70){nth_element(v.begin(),v.begin()+70,v.end(),rank);v.resize(70);} sort(v.begin(),v.end(),rank);
    }
    pt.opts=move(options); return pt;
}

struct Key { array<uint64_t,4> bits{}; int16_t last=-1; uint16_t h1=0,h2=0,h3=0;
    bool operator==(const Key&o)const{return bits==o.bits&&last==o.last&&h1==o.h1&&h2==o.h2&&h3==o.h3;}
};
struct KeyHash { size_t operator()(const Key&k)const noexcept{uint64_t h=0x9e3779b97f4a7c15ULL;for(auto x:k.bits){h^=FlatIndex::mix(x+h);h=(h<<13)|(h>>51);}h^=FlatIndex::mix((uint64_t(uint16_t(k.last))<<48)|(uint64_t(k.h1)<<32)|(uint64_t(k.h2)<<16)|k.h3);return h;}};
struct State { Key k; double score; vector<int> out; };
struct SpanOpt {int end=0; const vector<PhraseOption>* opts=nullptr; vector<PhraseOption> fallback;};
struct Decoder {
    const PhraseTable& pt; const LexModel& lex; const Lm& lm; const vector<string>& srcWords; const vector<string>& tgtWords; const unordered_map<string,int>& tgtMap;
    double lmW=.20,pfW=1.00,prW=.30,lfW=.20,lrW=.10,wordW=0.00,phraseW=.05,distW=-.15; int maxDist=5,beam=120, optCap=36;
    Decoder(const PhraseTable&p,const LexModel&l,const Lm&m,const vector<string>&sw,const vector<string>&tw,const unordered_map<string,int>&tm):pt(p),lex(l),lm(m),srcWords(sw),tgtWords(tw),tgtMap(tm){}
    bool covered(const Key&k,int i)const{return (k.bits[i>>6]>>(i&63))&1ULL;}
    void setbit(Key&k,int i)const{k.bits[i>>6]|=1ULL<<(i&63);}
    vector<int> decode(const vector<int>& s,const vector<string>& tokenText){
        int n=s.size(); if(n==0)return {1};
        if(n>256){ vector<int> out;for(int i=0;i<n;++i)out.push_back(-(i+1));return out; }
        vector<vector<SpanOpt>> spans(n);
        for(int i=0;i<n;++i){for(int len=1;len<=7&&i+len<=n;++len){vector<int> v(s.begin()+i,s.begin()+i+len);auto it=pt.srcMap.find(seqkey(v));if(it!=pt.srcMap.end()&&!pt.opts[it->second].empty()){spans[i].push_back({i+len-1,&pt.opts[it->second],{}});}else if(len==1){SpanOpt sp;sp.end=i;auto top=lex.top(s[i],12);for(auto z:top){PhraseOption o;o.tid=UINT32_MAX;o.pf=log(max(1e-10,z.second));o.pr=-4;o.lf=log(max(1e-10,z.second));o.lr=-4;o.cnt=(uint32_t)z.first+1;sp.fallback.push_back(o);}if(sp.fallback.empty()){sp.fallback.push_back({UINT32_MAX,-6,-4,-6,-4,0});}spans[i].push_back(move(sp));}}
            if(spans[i].empty()){SpanOpt sp;sp.end=i;sp.fallback.push_back({UINT32_MAX,-6,-4,-6,-4,0});spans[i].push_back(move(sp));}}
        vector<vector<State>> stacks(n+1); vector<unordered_map<Key,int,KeyHash>> seen(n+1);
        State init;init.score=0;init.k.last=-1;init.k.h1=init.k.h2=init.k.h3=lm.bos;stacks[0].push_back(init);seen[0].emplace(init.k,0);
        for(int d=0;d<n;++d){auto &cur=stacks[d];if(cur.empty())continue;if(cur.size()>(size_t)beam){nth_element(cur.begin(),cur.begin()+beam,cur.end(),[](const State&a,const State&b){return a.score>b.score;});cur.resize(beam);}
            for(const State& st:cur){int next=st.k.last+1;int lo=max(0,next-maxDist),hi=min(n-1,next+maxDist);if(st.k.last<0){lo=0;hi=min(n-1,maxDist);} for(int i=lo;i<=hi;++i){if(covered(st.k,i))continue;for(const auto& sp:spans[i]){int en=sp.end;if(en-i+1>7)continue;bool free=true;for(int j=i;j<=en;++j)if(covered(st.k,j)){free=false;break;}if(!free)continue;int jump=abs(i-next);if(st.k.last<0)jump=i;
                        if(sp.opts){uintptr_t p=(uintptr_t)sp.opts,lo=(uintptr_t)pt.opts.data(),hi=lo+pt.opts.size()*sizeof(vector<PhraseOption>);if(p<lo||p>=hi){fprintf(stderr,"bad option pointer row=%d i=%d n=%d\n",(int)g_row,i,n);continue;}if(sp.opts->size()>1000000){fprintf(stderr,"bad option size row=%d i=%d size=%zu\n",(int)g_row,i,sp.opts->size());continue;}} const vector<PhraseOption>& ov=sp.opts?*sp.opts:sp.fallback;int used=0;for(const auto&o:ov){if(used++>=optCap)break;const vector<int>* tp=nullptr;vector<int> copy;
                            if(o.tid!=UINT32_MAX)tp=&pt.targetSeq[o.tid];else {int tid=(o.cnt>1)?(int)o.cnt-1:0; if(tid<=0 || tid>(int)tgtWords.size()) { if(i<(int)tokenText.size()){auto it=tgtMap.find(tokenText[i]);if(it!=tgtMap.end())tid=it->second;} } if(tid>0&&tid<=(int)tgtWords.size())copy.push_back(tid);else copy.push_back(-(i+1));tp=&copy;}
                            Key k=st.k;for(int j=i;j<=en;++j)setbit(k,j);k.last=en;double sc=st.score+pfW*o.pf+prW*o.pr+lfW*o.lf+lrW*o.lr+phraseW+distW*jump+wordW*tp->size();
                            for(int w:*tp){uint32_t lmword=(w>0?(uint32_t)w:1U);sc+=lmW*lm.logp(k.h1,k.h2,k.h3,lmword);k.h1=k.h2;k.h2=k.h3;k.h3=(uint16_t)lmword;}
                            vector<int> out=st.out;out.insert(out.end(),tp->begin(),tp->end());int nd=d+(en-i+1);auto it=seen[nd].find(k);if(it==seen[nd].end()){int ix=stacks[nd].size();stacks[nd].push_back({k,sc,move(out)});seen[nd].emplace(k,ix);}else{State& old=stacks[nd][it->second];if(sc>old.score){old.score=sc;old.out=move(out);}}
                        }} }
            }
            // Limit memory of candidate stacks not yet expanded; all incoming paths to stack d+1 have been generated.
            int q=d+1;if(q<=n&&stacks[q].size()>(size_t)beam*4){auto& v=stacks[q];nth_element(v.begin(),v.begin()+beam*2,v.end(),[](const State&a,const State&b){return a.score>b.score;});v.resize(beam*2);seen[q].clear();for(int z=0;z<(int)v.size();++z)seen[q].emplace(v[z].k,z);}
        }
        auto &fin=stacks[n];if(fin.empty()){vector<int> o;for(int x:s)o.push_back(x?x:1);return o;}double best=-1e300;vector<int> out;for(auto &st:fin){double z=st.score+lmW*lm.logp(st.k.h1,st.k.h2,st.k.h3,lm.eos);if(z>best){best=z;out=st.out;}}
        if(out.empty())out.push_back(1);return out;
    }
};

void segv_trace(int){ char b[80]; int n0=snprintf(b,sizeof(b),"SEGV row=%d\n",(int)g_row); write(2,b,n0); void* a[40]; int n=backtrace(a,40); backtrace_symbols_fd(a,n,2); _Exit(139); }
int main(int argc,char**argv){
    signal(SIGSEGV,segv_trace); ios::sync_with_stdio(false);cin.tie(nullptr);
    string trainS=argc>1?argv[1]:"/data/train/source.de",trainT=argc>2?argv[2]:"/data/train/reference.en",testS=argc>3?argv[3]:"/data/dev/source.de",outF=argc>4?argv[4]:"/output/predictions.en";
    ifstream fs(trainS),ft(trainT);if(!fs||!ft){cerr<<"cannot open parallel training files\n";return 2;}
    unordered_map<string,int> sm,tm;vector<string> sw,tw;sm.reserve(150000);tm.reserve(70000);vector<Sentence> data;data.reserve(170000);string a,b;
    while(getline(fs,a)&&getline(ft,b)){Sentence q;q.s=parse_ids(a,sm,true,&sw);q.t=parse_ids(b,tm,true,&tw);q.su=uniqfreq(q.s);q.tu=uniqfreq(q.t);data.push_back(move(q));}
    cerr<<"read "<<data.size()<<" parallel segments, vocab "<<sw.size()<<" "<<tw.size()<<"\n";
    // Reserved language-model symbols follow the observed target vocabulary.
    uint16_t bos=(uint16_t)(tw.size()+1),eos=(uint16_t)(tw.size()+2);
    LexModel fwd=train_lex(data,false,(int)sw.size()+1,(int)tw.size()+1,5,"de-en");
    LexModel rev=train_lex(data,true,(int)tw.size()+1,(int)sw.size()+1,5,"en-de");
    PositionModel fp=train_pos(fwd,data,false,3,"de-en"),rp=train_pos(rev,data,true,3,"en-de");
    PhraseTable pt=extract_phrases(data,fwd,rev,fp,rp,7);
    Lm lm;lm.train(data,bos,eos);
    cerr<<"model ready; source phrase groups "<<pt.opts.size()<<"\n";
    ifstream in(testS);if(!in){cerr<<"cannot open input\n";return 3;}ofstream out(outF);if(!out){cerr<<"cannot open output\n";return 4;}string line;Decoder dec(pt,fwd,lm,sw,tw,tm);size_t row=0;
    while(getline(in,line)){g_row=(sig_atomic_t)(row+1);vector<int> ids=parse_ids(line,sm,false,nullptr);vector<string> toks;{istringstream is(line);string x;while(is>>x)toks.push_back(x);}vector<int> tr=dec.decode(ids,toks);if(tr.empty())tr.push_back(1);for(size_t i=0;i<tr.size();++i){if(i)out<<' ';int w=tr[i];if(w<0 && (size_t)(-w)<=toks.size())out<<toks[(size_t)(-w)-1];else if(w>0&&(size_t)w<=tw.size())out<<tw[w-1];else if(!toks.empty())out<<toks[min(i,toks.size()-1)];else out<<"the";}out<<'\n';++row;if(row%1000==0)cerr<<"decoded "<<row<<"\n";}
    cerr<<"wrote "<<row<<" lines\n";
    return 0;
}
