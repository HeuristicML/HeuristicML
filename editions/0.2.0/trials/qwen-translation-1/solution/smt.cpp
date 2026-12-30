// Standalone phrase-based statistical MT (no neural nets / gradient descent).
// IBM1/IBM2 EM alignment, phrase extraction, modified Kneser-Ney LM, stack decoder.
#include <bits/stdc++.h>
using namespace std;
typedef uint64_t u64; typedef uint32_t u32; typedef int32_t i32;

static inline u64 splitmix64(u64 x){ x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31); }
static inline u64 hcombine(u64 h, u64 v){ return splitmix64(h ^ (splitmix64(v)+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2))); }

template<class V> struct FlatHash {
    vector<u64> keys; vector<uint8_t> ctrl; vector<V> vals; size_t mask=0, sz=0;
    void init(size_t cap){ size_t c=1; while(c<cap) c<<=1; keys.assign(c,0); ctrl.assign(c,0); vals.assign(c,V()); mask=c-1; sz=0; }
    void clear(){ fill(ctrl.begin(),ctrl.end(),0); sz=0; }
    inline size_t slot(u64 k) const { size_t i=splitmix64(k)&mask; while(ctrl[i] && keys[i]!=k) i=(i+1)&mask; return i; }
    inline V* find(u64 k){ size_t i=slot(k); return ctrl[i]? &vals[i]:nullptr; }
    inline V get(u64 k) const { size_t i=slot(k); return ctrl[i]? vals[i]:V(); }
    inline V& ref(u64 k){ ensure(); size_t i=slot(k); if(!ctrl[i]){ ctrl[i]=1; keys[i]=k; vals[i]=V(); sz++; } return vals[i]; }
    inline void add(u64 k, float d){ ensure(); size_t i=slot(k); if(!ctrl[i]){ ctrl[i]=1; keys[i]=k; vals[i]=V(d); sz++; } else vals[i]+=d; }
    size_t capacity() const { return keys.size(); }
    void grow(){ size_t nc=keys.size()*2; vector<u64> nk(nc,0); vector<uint8_t> nc2(nc,0); vector<V> nv(nc,V()); size_t nm=nc-1;
        for(size_t i=0;i<keys.size();i++) if(ctrl[i]){ u64 k=keys[i]; size_t j=splitmix64(k)&nm; while(nc2[j]) j=(j+1)&nm; nc2[j]=1; nk[j]=k; nv[j]=vals[i]; }
        keys.swap(nk); ctrl.swap(nc2); vals.swap(nv); mask=nm; }
    inline void ensure(){ if(sz*10>=keys.size()*8) grow(); }
};

struct Vocab {
    unordered_map<string,int> s2i; vector<string> i2s;
    int get(const string& s){ auto it=s2i.find(s); if(it!=s2i.end()) return it->second; int id=i2s.size(); s2i[s]=id; i2s.push_back(s); return id; }
    int lookup(const string& s) const { auto it=s2i.find(s); return it==s2i.end()? -1: it->second; }
};
static vector<string> splitws(const string& s){ vector<string> r; size_t i=0,n=s.size(); while(i<n){ while(i<n && s[i]==' ')i++; size_t j=i; while(j<n && s[j]!=' ')j++; if(j>i) r.push_back(s.substr(i,j-i)); i=j; } return r; }
static vector<string> readlines(const string& p){ ifstream f(p); vector<string> r; string l; while(getline(f,l)) r.push_back(l); return r; }

// ---------------- language model: modified Kneser-Ney ----------------
struct CtxStat { float total=0,n1=0,n2=0,n3=0,gamma=0; };
struct LM {
    int N=5;
    vector<FlatHash<u32>> cnt;      // per order ngram hash -> count (raw for top, continuation for lower)
    vector<FlatHash<CtxStat>> ctx;  // per order context hash -> stats
    vector<u64> seed;
    vector<float> D1,D2,D3;
    float uni_total=0, floorp=1e-9f;
    FlatHash<float> cache;
    u64 hashseq(const vector<int>& ids, int order) const { u64 h=seed[order]; for(int x:ids) h=hcombine(h,(u64)x); return h?h:1; }
    void build(const vector<vector<int>>& sents, int order, size_t cap){
        N=order; cnt.resize(N+1); ctx.resize(N+1); seed.resize(N+1); D1.resize(N+1);D2.resize(N+1);D3.resize(N+1);
        for(int n=1;n<=N;n++){ seed[n]=0x9e3779b97f4a7c15ULL*n; cnt[n].init(cap); }
        // raw counts for all orders
        vector<FlatHash<u32>> raw(N+1);
        for(int n=1;n<=N;n++) raw[n].init(cap);
        for(auto& s:sents){
            vector<int> ids; ids.push_back(0); for(int w:s) ids.push_back(w); ids.push_back(1); // BOS=0 EOS=1
            int L=ids.size();
            for(int n=1;n<=N;n++){
                for(int i=0;i+n-1<L;i++){
                    u64 h=seed[n]; for(int k=0;k<n;k++) h=hcombine(h,(u64)ids[i+k]);
                    raw[n].ref(h?h:1)++;
                }
            }
        }
        // continuation counts for orders < N from raw[n+1]: need suffix hash.
        // We stored only full hash; recompute suffix by scanning corpus with a set of seen ngrams? Instead:
        // build cont by iterating raw[n+1] entries is impossible without tokens; so scan corpus again tracking distinct ngrams via raw counts==? Use per-ngram first-occurrence trick: decrement? We'll scan and use a separate seen map keyed by ngram hash storing count; when count transitions 0->1 increment cont[suffix].
        vector<FlatHash<u32>> cont(N+1);
        for(int n=1;n<N;n++) cont[n].init(cap);
        // For each order n+1, scan corpus; maintain seen counts in a map; on first sight of ngram, add 1 to cont[n] at suffix hash.
        for(int n=1;n<N;n++){
            FlatHash<u32> seen; seen.init(cap);
            for(auto& s:sents){
                vector<int> ids; ids.push_back(0); for(int w:s) ids.push_back(w); ids.push_back(1);
                int L=ids.size();
                if(L<n+1) continue;
                // rolling: compute hashes of all (n+1)-grams and their suffix n-grams
                for(int i=0;i+n< L;i++){
                    u64 h=seed[n+1]; for(int k=0;k<=n;k++) h=hcombine(h,(u64)ids[i+k]);
                    u64 k=h?h:1;
                    u32& c=seen.ref(k);
                    if(c==0){
                        u64 sh=seed[n]; for(int k2=1;k2<=n;k2++) sh=hcombine(sh,(u64)ids[i+k2]);
                        cont[n].ref(sh?sh:1)++;
                    }
                    c++;
                }
            }
        }
        // choose counts: top order raw[N], lower cont[n]
        for(int n=1;n<=N;n++){
            FlatHash<u32>& src = (n==N)? raw[N] : cont[n];
            cnt[n].init(src.capacity());
            // copy entries and build context stats
            ctx[n].init(src.capacity());
            for(size_t i=0;i<src.capacity();i++) if(src.ctrl[i]){
                u64 k=src.keys[i]; u32 c=src.vals[i];
                cnt[n].ref(k)=c;
            }
            // context stats: need context hash per entry. Recompute by scanning corpus? We can derive prefix hash if we store it. Instead scan corpus once more accumulating per-context totals and N1/N2/N3 using final ngram counts.
        }
        // Build context stats by scanning corpus and using cnt[n] counts; track per-context via map keyed by context hash; but N1/N2/N3 need distinct words per context with their counts -> use per-context aggregation over ngram entries. We'll scan corpus, for each ngram compute context hash and word; use a map context->(total,n1,n2,n3) but need per-word counts once. Use seen-per-context trick: iterate corpus; for each ngram occurrence, look up its count c in cnt[n]; to avoid double counting Nk, only process when we first see the ngram in this scan (seen map). Then add to ctx stats.
        for(int n=1;n<=N;n++){
            FlatHash<u32> seen; seen.init(cnt[n].capacity());
            for(auto& s:sents){
                vector<int> ids; ids.push_back(0); for(int w:s) ids.push_back(w); ids.push_back(1);
                int L=ids.size(); if(L<n) continue;
                for(int i=0;i+n-1<L;i++){
                    u64 h=seed[n]; for(int k=0;k<n;k++) h=hcombine(h,(u64)ids[i+k]);
                    u64 k=h?h:1;
                    u32& sc=seen.ref(k);
                    if(sc==0){
                        u32 c=cnt[n].get(k);
                        u64 ch=seed[n]; for(int k2=0;k2<n-1;k2++) ch=hcombine(ch,(u64)ids[i+k2]);
                        if(n==1) ch=seed[1]; // unigram context = empty
                        CtxStat& st=ctx[n].ref(ch?ch:1);
                        st.total+=c;
                        if(c==1) st.n1++; else if(c==2) st.n2++; else if(c>=3) st.n3++;
                    }
                    sc++;
                }
            }
        }
        // discounts per order from counts-of-counts
        for(int n=1;n<=N;n++){
            double n1=0,n2=0,n3=0,n4=0;
            for(size_t i=0;i<cnt[n].capacity();i++) if(cnt[n].ctrl[i]){ u32 c=cnt[n].vals[i]; if(c==1)n1++; else if(c==2)n2++; else if(c==3)n3++; else if(c==4)n4++; }
            double Y = (n1+2*n2)>0? n1/(n1+2*n2):0.5;
            double d1 = n1>0? 1-2*Y*(n2/n1):0.5;
            double d2 = n2>0? 2-3*Y*(n3/n2):1.5;
            double d3 = n3>0? 3-4*Y*(n4/n3):2.5;
            D1[n]=max(0.0,min(1.0,d1)); D2[n]=max(1.0,min(2.0,d2)); D3[n]=max(2.0,min(3.0,d3));
            // gamma per context
            for(size_t i=0;i<ctx[n].capacity();i++) if(ctx[n].ctrl[i]){
                CtxStat& st=ctx[n].vals[i];
                if(st.total>0) st.gamma=(D1[n]*st.n1+D2[n]*st.n2+D3[n]*st.n3)/st.total;
            }
            fprintf(stderr,"LM order %d types=%zu D=%.3f/%.3f/%.3f\n",n,cnt[n].sz,D1[n],D2[n],D3[n]);
        }
        uni_total=0; for(size_t i=0;i<ctx[1].capacity();i++) if(ctx[1].ctrl[i]) uni_total+=ctx[1].vals[i].total;
        cache.init(1<<22);
    }
    float discount(int n, u32 c) const { if(c==0)return 0; if(c==1)return D1[n]; if(c==2)return D2[n]; return D3[n]; }
    // score word w given context ids (last up to N-1, most recent last). returns probability.
    float prob(const vector<int>& context, int w) {
        // try full order down to 1
        int maxn=min(N,(int)context.size()+1);
        return prob_rec(context, w, maxn);
    }
    float prob_rec(const vector<int>& context, int w, int n) {
        if(n==1){
            u64 k=hashseq({w},1);
            u32 c=cnt[1].get(k);
            float p = uni_total>0? (float)c/uni_total : 0;
            return p>floorp? p: floorp;
        }
        int cl=min((int)context.size(), n-1);
        vector<int> cids(context.end()-cl, context.end());
        u64 ch=hashseq(cids,n);
        CtxStat* st=ctx[n].find(ch?ch:1);
        if(!st || st->total==0) return prob_rec(context,w,n-1);
        vector<int> full=cids; full.push_back(w);
        u64 k=hashseq(full,n);
        u32 c=cnt[n].get(k);
        float disc = c>0? max(0.0f,(float)c-discount(n,c))/st->total : 0.0f;
        float lower = prob_rec(context,w,n-1);
        float p = disc + st->gamma*lower;
        return p>floorp? p: floorp;
    }
    float logprob(const vector<int>& context,int w) {
        int cl=min((int)context.size(),N-1);
        vector<int> cids(context.end()-cl,context.end());
        vector<int> full=cids; full.push_back(w);
        u64 k=hashseq(full,N);
        float* cached=cache.find(k?k:1);
        if(cached) return *cached;
        float p=prob(cids,w);
        float lp=logf(p);
        cache.ref(k?k:1)=lp;
        return lp;
    }
};

// ---------------- phrase table ----------------
struct PhraseOpt { float pf,pb,lf,lb; int tgt_len; vector<int> tgt; };
struct PhraseGroup { vector<int> src; vector<PhraseOpt> opts; };
struct PT {
    vector<PhraseGroup> groups;
    FlatHash<u32> index; // src hash -> group id+1
    u64 seed=0x123456789abcdefULL;
    u64 hashsrc(const vector<int>& s) const { u64 h=seed; for(int x:s) h=hcombine(h,(u64)x); return h?h:1; }
    void build_index(){ index.init(groups.size()*2+16); for(size_t g=0;g<groups.size();g++){ u64 k=hashsrc(groups[g].src); index.ref(k)=g+1; } }
    const PhraseGroup* lookup(const vector<int>& s) { u64 k=hashsrc(s); u32* v=index.find(k); if(!v) return nullptr; const PhraseGroup& g=groups[*v-1]; if(g.src.size()!=s.size()) return nullptr; for(size_t i=0;i<s.size();i++) if(g.src[i]!=s[i]) return nullptr; return &g; }
};

// ---------------- globals ----------------
Vocab svocab, tvocab;
vector<vector<int>> train_s, train_t;
FlatHash<float> t_fwd, t_bwd; // IBM1 lexical tables keyed (f<<32)|e
LM lm; PT pt;
int MAXLEN=80;

static u64 pairkey(int f,int e){ u64 k=((u64)(u32)f<<32)|(u32)e; return k?k:1; }

void ibm1(vector<vector<int>>& F, vector<vector<int>>& E, FlatHash<float>& t, int iters, int fvs, int evs){
    // F includes NULL at position 0 (id 0 reserved? we use special null id = -1? use id 0 in source vocab as NULL)
    size_t cap=1<<24;
    FlatHash<float> counts; counts.init(cap);
    t.init(cap);
    // init uniform over target vocab
    float uni=1.0f/evs;
    for(size_t si=0;si<F.size();si++){
        for(int e:E[si]) for(int f:F[si]) t.ref(pairkey(f,e))=uni;
    }
    vector<float> ftotal;
    for(int it=0;it<iters;it++){
        counts.clear(); ftotal.assign(fvs+1,0);
        for(size_t si=0;si<F.size();si++){
            auto& f=F[si]; auto& e=E[si];
            for(int ej:e){
                float tot=0; for(int fi:f) tot+=t.get(pairkey(fi,ej));
                if(tot<=0) continue; float inv=1.0f/tot;
                for(int fi:f){ float c=t.get(pairkey(fi,ej))*inv; counts.add(pairkey(fi,ej),c); ftotal[fi+1]+=c; }
            }
        }
        // rebuild t
        FlatHash<float> nt; nt.init(cap);
        for(size_t i=0;i<counts.capacity();i++) if(counts.ctrl[i]){
            u64 k=counts.keys[i]; int f=(int)(k>>32); float den=ftotal[f+1];
            if(den>0) nt.ref(k)=counts.vals[i]/den;
        }
        t=move(nt);
        fprintf(stderr,"ibm1 iter %d pairs=%zu\n",it,t.sz);
    }
}

// ---------------- IBM2 ----------------
struct IBM2 {
    int M; vector<float> a; // a[((l*(M+1)+m)*(M+1)+j)*(M+1)+i]
    IBM2(int M_=80):M(M_){ size_t d=M+1; a.assign(d*d*d*d,0.0f); }
    inline size_t idx(int l,int m,int j,int i) const { return (((size_t)l*(M+1)+m)*(M+1)+j)*(M+1)+i; }
    void init_uniform(){ int d=M+1; for(int l=1;l<=M;l++) for(int m=1;m<=M;m++) for(int j=0;j<m;j++){ float v=1.0f/(l+1); for(int i=0;i<=l;i++) a[idx(l,m,j,i)]=v; } }
    void train(vector<vector<int>>& F, vector<vector<int>>& E, FlatHash<float>& t, int iters, int fvs){
        init_uniform();
        size_t cap=1<<24; FlatHash<float> counts; counts.init(cap);
        vector<float> acount(a.size());
        vector<float> ftotal(fvs+1);
        for(int it=0;it<iters;it++){
            counts.clear(); fill(acount.begin(),acount.end(),0.0f); fill(ftotal.begin(),ftotal.end(),0.0f);
            for(size_t si=0;si<F.size();si++){
                int l=F[si].size()-1, m=E[si].size(); if(l>M||m>M||l<1||m<1) continue;
                auto& f=F[si]; auto& e=E[si];
                for(int j=0;j<m;j++){
                    int ej=e[j]; float tot=0;
                    for(int i=0;i<=l;i++) tot+=t.get(pairkey(f[i],ej))*a[idx(l,m,j,i)];
                    if(tot<=0) continue; float inv=1.0f/tot;
                    for(int i=0;i<=l;i++){ float c=t.get(pairkey(f[i],ej))*a[idx(l,m,j,i)]*inv; counts.add(pairkey(f[i],ej),c); acount[idx(l,m,j,i)]+=c; ftotal[f[i]+1]+=c; }
                }
            }
            FlatHash<float> nt; nt.init(cap);
            for(size_t i=0;i<counts.capacity();i++) if(counts.ctrl[i]){ u64 k=counts.keys[i]; int f=(int)(k>>32); float den=ftotal[f+1]; if(den>0) nt.ref(k)=counts.vals[i]/den; }
            t=move(nt);
            for(int l=1;l<=M;l++) for(int m=1;m<=M;m++) for(int j=0;j<m;j++){ float s=0; for(int i=0;i<=l;i++) s+=acount[idx(l,m,j,i)]; if(s>0){ float inv=1.0f/s; for(int i=0;i<=l;i++) a[idx(l,m,j,i)]*=inv; } }
            fprintf(stderr,"ibm2 iter %d pairs=%zu\n",it,t.sz);
        }
    }
    // viterbi: for each target j best source i (0=NULL)
    vector<pair<int,int>> align(const vector<int>& f,const vector<int>& e, FlatHash<float>& t){
        int l=f.size()-1,m=e.size(); vector<pair<int,int>> links;
        for(int j=0;j<m;j++){
            int bi=0; float bp=-1;
            for(int i=0;i<=l;i++){
                float p=t.get(pairkey(f[i],e[j]));
                if(l<=M&&m<=M) p*=a[idx(l,m,j,i)];
                if(p>bp){bp=p;bi=i;}
            }
            if(bi>0) links.push_back({bi-1,j}); // 0-based source/target
        }
        return links;
    }
};

// grow-diag-final-and symmetrization
int SYM=1; int LEXMODE=0; int IBM2ITERS=3; int USEHMM=1; int HMMITERS=5;
vector<pair<int,int>> symmetrize(const vector<pair<int,int>>& fwd,const vector<pair<int,int>>& bwd,int l,int m){
    vector<vector<uint8_t>> A(l,vector<uint8_t>(m,0)),B(l,vector<uint8_t>(m,0)),U(l,vector<uint8_t>(m,0)),I(l,vector<uint8_t>(m,0));
    for(auto&p:fwd){A[p.first][p.second]=1;U[p.first][p.second]=1;}
    for(auto&p:bwd){B[p.first][p.second]=1;U[p.first][p.second]=1;}
    for(int i=0;i<l;i++)for(int j=0;j<m;j++) I[i][j]=A[i][j]&&B[i][j];
    vector<uint8_t> fa(l,0),fb(m,0);
    auto aligned=[&](int i,int j){ for(int x=0;x<l;x++) if(I[x][j]) {fb[j]=1;} for(int y=0;y<m;y++) if(I[i][y]){fa[i]=1;} };
    // recompute coverage properly
    fill(fa.begin(),fa.end(),0); fill(fb.begin(),fb.end(),0);
    for(int i=0;i<l;i++)for(int j=0;j<m;j++) if(I[i][j]){fa[i]=1;fb[j]=1;}
    vector<pair<int,int>> res;
    for(int i=0;i<l;i++)for(int j=0;j<m;j++) if(I[i][j]) res.push_back({i,j});
    if(SYM==0) return res;
    int dx[8]={-1,1,0,0,-1,-1,1,1}, dy[8]={0,0,-1,1,-1,1,-1,1};
    bool changed=true;
    while(changed){ changed=false;
        for(int i=0;i<l;i++)for(int j=0;j<m;j++) if(I[i][j]){
            for(int d=0;d<8;d++){ int ni=i+dx[d],nj=j+dy[d]; if(ni<0||ni>=l||nj<0||nj>=m) continue;
                if(U[ni][nj] && !I[ni][nj] && (!fa[ni]||!fb[nj])){ I[ni][nj]=1; fa[ni]=1; fb[nj]=1; res.push_back({ni,nj}); changed=true; }
            }
        }
    }
    if(SYM>=2){ for(int i=0;i<l;i++)for(int j=0;j<m;j++) if(A[i][j]&&!I[i][j]&&(!fa[i]||!fb[j])){ I[i][j]=1; fa[i]=1; fb[j]=1; res.push_back({i,j}); } }
    if(SYM>=3){ for(int i=0;i<l;i++)for(int j=0;j<m;j++) if(U[i][j]&&!I[i][j]&&(!fa[i]||!fb[j])){ I[i][j]=1; fa[i]=1; fb[j]=1; res.push_back({i,j}); } }
    return res;
}

// phrase extraction
struct RawPhrase { vector<int> src,tgt; u32 count=0; float lfl=0,lbl=0; };
static u64 phrasepairhash(const vector<int>& s,const vector<int>& t){ u64 h=0xabcdef123456789ULL; for(int x:s)h=hcombine(h,(u64)x); h=hcombine(h,0xdeadbeef); for(int x:t)h=hcombine(h,(u64)x); return h?h:1; }

void extract_phrases(vector<vector<pair<int,int>>>& aligns, int maxsrc, int maxtgt, vector<RawPhrase>& phrases, FlatHash<u32>& scount, FlatHash<u32>& tcount){
    size_t cap=1<<25; phrases.reserve(1<<24);
    FlatHash<u32> pindex; pindex.init(cap); // hash -> phrase id+1
    scount.init(1<<22); tcount.init(1<<22);
    for(size_t si=0;si<train_s.size();si++){
        auto& f=train_s[si]; auto& e=train_t[si]; auto& al=aligns[si];
        int l=f.size(),m=e.size();
        vector<vector<int>> stot(l); vector<vector<int>> ttos(m);
        vector<uint8_t> fa(l,0),ta(m,0);
        for(auto&p:al){ if(p.first<l&&p.second<m){ stot[p.first].push_back(p.second); ttos[p.second].push_back(p.first); fa[p.first]=1; ta[p.second]=1; } }
        for(int i1=0;i1<l;i1++){
            for(int i2=i1;i2<min(l,i1+maxsrc);i2++){
                // tight target range
                int tmin=m,tmax=-1; bool ok=true;
                for(int i=i1;i<=i2;i++){ for(int j:stot[i]){ if(j<tmin)tmin=j; if(j>tmax)tmax=j; } }
                if(tmax<tmin) continue; // no alignment
                // extend over unaligned target words
                int j1=tmin,j2=tmax;
                while(j1>0 && !ta[j1-1]) j1--;
                while(j2+1<m && !ta[j2+1]) j2++;
                if(j2-j1+1>maxtgt) continue;
                // check no target word in [j1,j2] aligns outside [i1,i2]
                bool ok2=true;
                for(int j=j1;j<=j2;j++){ for(int i:ttos[j]) if(i<i1||i>i2){ok2=false;break;} if(!ok2)break; }
                if(!ok2) continue;
                // also source words in span must not align outside target span (guaranteed by tight range + extension over unaligned only)
                vector<int> sp(f.begin()+i1,f.begin()+i2+1), tp(e.begin()+j1,e.begin()+j2+1);
                u64 k=phrasepairhash(sp,tp);
                u32* pid=pindex.find(k);
                int id;
                if(pid){ id=*pid-1; phrases[id].count++; }
                else {
                    // alignment-aware lexical weights
                    float lfl=0; if(LEXMODE==0){ id=phrases.size(); pindex.ref(k)=id+1; phrases.push_back({sp,tp,1,0,0}); } else {
                    for(int j=j1;j<=j2;j++){
                        float sm=0; int cnt=0;
                        for(int i:ttos[j]) if(i>=i1&&i<=i2){ sm+=t_fwd.get(pairkey(f[i],e[j])); cnt++; }
                        if(cnt==0){ for(int i=i1;i<=i2;i++) sm+=t_fwd.get(pairkey(f[i],e[j])); cnt=i2-i1+1; }
                        lfl+=logf(max(sm/cnt,1e-7f));
                    }
                    float lbl=0;
                    for(int i=i1;i<=i2;i++){
                        float sm=0; int cnt=0;
                        for(int j:stot[i]) if(j>=j1&&j<=j2){ sm+=t_bwd.get(pairkey(e[j],f[i])); cnt++; }
                        if(cnt==0){ for(int j=j1;j<=j2;j++) sm+=t_bwd.get(pairkey(e[j],f[i])); cnt=j2-j1+1; }
                        lbl+=logf(max(sm/cnt,1e-7f));
                    }
                    id=phrases.size(); pindex.ref(k)=id+1; phrases.push_back({sp,tp,1,lfl,lbl});
                    }
                }
                u64 sk=pt.hashsrc(sp); scount.add(sk,1);
                u64 tk=pt.hashsrc(tp); tcount.add(tk,1);
            }
        }
        if(si%20000==0) fprintf(stderr,"extract %zu phrases=%zu\n",si,phrases.size());
    }
    { size_t tot=0; for(auto&p:phrases) tot+=p.count; fprintf(stderr,"extract done phrases=%zu total=%zu\n",phrases.size(),tot); }
}

// HMM alignment (Vogel-style) with geometric jump distributions, Baum-Welch EM. No gradient steps.
struct HMM {
    float stay=0.5f, fwd=0.3f, bwd=0.2f, rf=0.5f, rb=0.5f;
    void train(vector<vector<int>>& F, vector<vector<int>>& E, FlatHash<float>& t, int iters, int fvs){
        size_t cap=1<<24; FlatHash<float> counts; counts.init(cap);
        vector<float> ftotal(fvs+1);
        for(int it=0;it<iters;it++){
            counts.clear(); fill(ftotal.begin(),ftotal.end(),0.0f);
            double cstay=0,cfwd=0,cbwd=0,sfwd=0,sbwd=0;
            for(size_t si=0;si<F.size();si++){
                int l=F[si].size()-1, m=E[si].size(); if(l<1||m<1||l>MAXLEN||m>MAXLEN) continue;
                auto& f=F[si]; auto& e=E[si];
                // emission matrix em[j][i]
                vector<vector<float>> em(m, vector<float>(l+1));
                for(int j=0;j<m;j++) for(int i=1;i<=l;i++) em[j][i]=t.get(pairkey(f[i],e[j]));
                vector<vector<float>> al(m, vector<float>(l+1,0)), be(m, vector<float>(l+1,0));
                vector<float> Z(m,0);
                // forward
                for(int i=1;i<=l;i++) al[0][i]=em[0][i]/l;
                for(int j=1;j<m;j++){
                    vector<float> Fs(l+2,0), Bs(l+2,0);
                    for(int i=2;i<=l;i++) Fs[i]=al[j-1][i-1]+rf*Fs[i-1];
                    for(int i=l-1;i>=1;i--) Bs[i]=al[j-1][i+1]+rb*Bs[i+1];
                    float z=0;
                    for(int i=1;i<=l;i++){
                        float tr=stay*al[j-1][i]+fwd*(1-rf)*Fs[i]+bwd*(1-rb)*Bs[i];
                        al[j][i]=em[j][i]*tr; z+=al[j][i];
                    }
                    if(z<=0) z=1e-30f; Z[j]=z;
                    for(int i=1;i<=l;i++) al[j][i]/=z;
                }
                // backward
                for(int i=1;i<=l;i++) be[m-1][i]=1.0f;
                for(int j=m-2;j>=0;j--){
                    vector<float> g(l+2,0); for(int i=1;i<=l;i++) g[i]=em[j+1][i]*be[j+1][i];
                    vector<float> Fs(l+2,0), Bs(l+2,0);
                    for(int i=l-1;i>=1;i--) Fs[i]=g[i+1]+rf*Fs[i+1]; // sum_{k>i} rf^(k-i-1) g[k]
                    for(int i=2;i<=l;i++) Bs[i]=g[i-1]+rb*Bs[i-1];
                    for(int i=1;i<=l;i++) be[j][i]=stay*g[i]+fwd*(1-rf)*Fs[i]+bwd*(1-rb)*Bs[i];
                    // scale backward by Z[j+1] to match alpha scaling
                    for(int i=1;i<=l;i++) be[j][i]/=Z[j+1];
                }
                // gamma and emission counts
                for(int j=0;j<m;j++){
                    float z=0; vector<float> ga(l+1,0);
                    for(int i=1;i<=l;i++){ ga[i]=al[j][i]*be[j][i]; z+=ga[i]; }
                    if(z<=0) z=1e-30f;
                    for(int i=1;i<=l;i++){ float p=ga[i]/z; counts.add(pairkey(f[i],e[j]),p); ftotal[f[i]+1]+=p; }
                }
                // transition counts between j and j+1
                for(int j=0;j<m-1;j++){
                    vector<float> g(l+2,0); for(int i=1;i<=l;i++) g[i]=em[j+1][i]*be[j+1][i];
                    // xi(i->k) = al[j][i]*a(k-i)*g[k] / Z[j+1]  (al scaled, be scaled) -> normalization: sum_i al[j][i]*be[j][i]=1? approx
                    // compute per i using recurrences for forward/backward sums of g
                    vector<float> Fs(l+2,0), Bs(l+2,0);
                    for(int i=l-1;i>=1;i--) Fs[i]=g[i+1]+rf*Fs[i+1];
                    for(int i=2;i<=l;i++) Bs[i]=g[i-1]+rb*Bs[i-1];
                    // distance-weighted sums for rf/rb MLE: need sum (k-i-1)*rf^(k-i-1)*g[k]
                    vector<float> Fd(l+2,0), Bd(l+2,0);
                    for(int i=l-1;i>=1;i--) Fd[i]=Fs[i+1]+rf*Fd[i+1]; // sum (k-i-1) rf^(k-i-1) g[k]
                    for(int i=2;i<=l;i++) Bd[i]=Bs[i-1]+rb*Bd[i-1];
                    float norm=0; for(int i=1;i<=l;i++) norm+=al[j][i]*be[j][i];
                    if(norm<=0) norm=1e-30f;
                    for(int i=1;i<=l;i++){
                        float aij=al[j][i]/norm;
                        cstay += aij*stay*g[i];
                        float fw=aij*fwd*(1-rf)*Fs[i]; cfwd+=fw; sfwd+=aij*fwd*(1-rf)*Fd[i];
                        float bw=aij*bwd*(1-rb)*Bs[i]; cbwd+=bw; sbwd+=aij*bwd*(1-rb)*Bd[i];
                    }
                }
            }
            // update t
            FlatHash<float> nt; nt.init(cap);
            for(size_t i=0;i<counts.capacity();i++) if(counts.ctrl[i]){ u64 k=counts.keys[i]; int f=(int)(k>>32); float den=ftotal[f+1]; if(den>0) nt.ref(k)=counts.vals[i]/den; }
            t=move(nt);
            double tot=cstay+cfwd+cbwd; if(tot>0){ stay=cstay/tot; fwd=cfwd/tot; bwd=cbwd/tot; }
            if(cfwd>0){ float mean=sfwd/cfwd; rf=max(0.05f,min(0.9f, mean/(mean+1))); } // E[d-1]=r/(1-r) -> r=mean/(mean+1)
            if(cbwd>0){ float mean=sbwd/cbwd; rb=max(0.05f,min(0.9f, mean/(mean+1))); }
            fprintf(stderr,"hmm iter %d stay=%.3f fwd=%.3f bwd=%.3f rf=%.3f rb=%.3f pairs=%zu\n",it,stay,fwd,bwd,rf,rb,t.sz);
        }
    }
    vector<pair<int,int>> align(const vector<int>& f,const vector<int>& e, FlatHash<float>& t){
        int l=f.size()-1,m=e.size(); vector<pair<int,int>> links; if(l<1||m<1) return links;
        vector<vector<float>> em(m, vector<float>(l+1));
        for(int j=0;j<m;j++) for(int i=1;i<=l;i++) em[j][i]=t.get(pairkey(f[i],e[j]));
        vector<vector<float>> al(m, vector<float>(l+1,0)); vector<vector<int>> bp(m, vector<int>(l+1,0));
        for(int i=1;i<=l;i++) al[0][i]=em[0][i]/l;
        for(int j=1;j<m;j++){
            vector<float> Fs(l+2,0), Bs(l+2,0); vector<int> Fp(l+2,0), Bp(l+2,0);
            for(int i=2;i<=l;i++){ float a=al[j-1][i-1], b=rf*Fs[i-1]; if(a>=b){Fs[i]=a;Fp[i]=i-1;} else {Fs[i]=b;Fp[i]=Fp[i-1];} }
            for(int i=l-1;i>=1;i--){ float a=al[j-1][i+1], b=rb*Bs[i+1]; if(a>=b){Bs[i]=a;Bp[i]=i+1;} else {Bs[i]=b;Bp[i]=Bp[i+1];} }
            for(int i=1;i<=l;i++){
                float s=stay*al[j-1][i]; int bi=i;
                float fv=fwd*(1-rf)*Fs[i]; if(fv>s){s=fv;bi=Fp[i];}
                float bv=bwd*(1-rb)*Bs[i]; if(bv>s){s=bv;bi=Bp[i];}
                al[j][i]=em[j][i]*s; bp[j][i]=bi;
            }
        }
        int bi=1; float bv=-1; for(int i=1;i<=l;i++) if(al[m-1][i]>bv){bv=al[m-1][i];bi=i;}
        vector<int> path(m); path[m-1]=bi; for(int j=m-1;j>=1;j--) path[j-1]=bp[j][path[j]];
        for(int j=0;j<m;j++) links.push_back({path[j]-1,j});
        return links;
    }
};

// ---------------- decoder ----------------
struct Weights { float pf=0.25f,pb=0.25f,lf=0.25f,lb=0.5f,lm=1.0f,word=2.0f,phrase=1.5f,dist=-0.3f; };
Weights W;
int BEAM=100, DISTLIM=6, MAXSRC=7, TOPK=20; float THRESH=20.0f;

struct Mask { u64 w[3]={0,0,0}; 
    inline bool get(int i)const{return (w[i>>6]>>(i&63))&1;} 
    inline void set(int i){w[i>>6]|=1ULL<<(i&63);} 
    inline bool operator==(const Mask&o)const{return w[0]==o.w[0]&&w[1]==o.w[1]&&w[2]==o.w[2];}
};
struct Hyp { Mask cov; int ncov=0; float score=0,future=0; array<int,4> last={0,0,0,0}; int last_end=0; int prev=-1; int gid=-1,opt=-1,ss=0,sl=0; };

static vector<vector<float>> bestcost; // [pos][len]
static void compute_bestcost(const vector<int>& src){
    int L=src.size(); bestcost.assign(L, vector<float>(MAXSRC+1,-1e9f));
    for(int i=0;i<L;i++){
        // identity single
        float idc = W.word*1 + W.phrase; // trans=0 for identity
        bestcost[i][1]=idc;
        vector<int> span;
        for(int len=1;len<=MAXSRC && i+len<=L;len++){
            span.push_back(src[i+len-1]);
            const PhraseGroup* g=pt.lookup(span);
            if(g){ for(auto& o:g->opts){ float s=W.pf*logf(o.pf)+W.pb*logf(o.pb)+W.lf*logf(o.lf)+W.lb*logf(o.lb)+W.word*o.tgt_len+W.phrase; if(s>bestcost[i][len]) bestcost[i][len]=s; } }
        }
    }
}
static float future_cost(const Mask& cov,int L){
    // dp
    static float dp[256]; dp[L]=0;
    for(int i=L-1;i>=0;i--){
        if(cov.get(i)){ dp[i]=dp[i+1]; continue; }
        float b=dp[i+1]+bestcost[i][1];
        for(int len=2;len<=MAXSRC && i+len<=L;len++){ float v=bestcost[i][len]+dp[i+len]; if(v>b)b=v; }
        dp[i]=b;
    }
    return dp[0];
}

static u64 hypkey(const Hyp& h){ u64 k=splitmix64(h.cov.w[0]+0x9e3779b97f4a7c15ULL); k=hcombine(k,h.cov.w[1]); k=hcombine(k,h.cov.w[2]); u64 st=0; for(int x:h.last) st=hcombine(st,(u64)x); k=hcombine(k,st); k=hcombine(k,(u64)h.last_end); return k?k:1; }

// LM state transition cache
struct TransCache { float delta; array<int,4> last; };
static FlatHash<TransCache> tcache;
static long long use_len[16]={0}; static long long use_tot=0;

static float lm_phrase(const array<int,4>& state, const vector<int>& tgt, array<int,4>& nstate){
    u64 st=0; for(int x:state) st=hcombine(st,(u64)x);
    // key by state + phrase content hash
    u64 ph=0x5555; for(int x:tgt) ph=hcombine(ph,(u64)x);
    u64 k=hcombine(st,ph); k=k?k:1;
    TransCache* c=tcache.find(k);
    if(c){ nstate=c->last; return c->delta; }
    vector<int> ctx(state.begin(),state.end());
    float d=0; array<int,4> ns=state;
    for(int w:tgt){ d+=lm.logprob(ctx,w); ctx.push_back(w); if(ctx.size()>4) ctx.erase(ctx.begin()); ns={ns[1],ns[2],ns[3],w}; }
    nstate=ns;
    if(tcache.sz*10 < tcache.capacity()*7) tcache.ref(k)=TransCache{d,ns};
    return d;
}

string decode_sentence(const vector<int>& src){
    int L=src.size(); if(L==0) return "";
    if(L>190){ // fallback: chunk monotone word translation
        // still decode but mask limited; use simple greedy
    }
    compute_bestcost(src);
    vector<Hyp> arena; arena.reserve(1<<16);
    vector<vector<int>> stacks(L+1);
    Hyp h0; h0.last={0,0,0,0}; h0.score=0; h0.future=future_cost(h0.cov,L); h0.ncov=0; h0.last_end=0;
    arena.push_back(h0); stacks[0].push_back(0);
    vector<int> first_unc(L+1);
    for(int s=0;s<L;s++){
        auto& stk=stacks[s]; if(stk.empty()) continue;
        // recombine
        unordered_map<u64,int> best; best.reserve(stk.size()*2);
        vector<int> keep;
        for(int idx:stk){ Hyp& h=arena[idx]; u64 k=hypkey(h); auto it=best.find(k); if(it==best.end()){ best[k]=idx; keep.push_back(idx);} else { if(h.score>arena[it->second].score){ arena[it->second]=h; } } }
        // sort by score+future
        sort(keep.begin(),keep.end(),[&](int a,int b){ return arena[a].score+arena[a].future > arena[b].score+arena[b].future; });
        if((int)keep.size()>BEAM) keep.resize(BEAM);
        float top=arena[keep[0]].score+arena[keep[0]].future;
        // expand
        for(int idx:keep){
            Hyp h=arena[idx];
            if(h.score+h.future < top-THRESH) continue;
            // first uncovered
            int fu=0; while(fu<L && h.cov.get(fu)) fu++;
            for(int i=0;i<L;i++){
                if(h.cov.get(i)) continue;
                int dist=abs(i-h.last_end);
                if(dist>DISTLIM && i!=fu) continue;
                vector<int> span;
                for(int len=1;len<=MAXSRC && i+len<=L;len++){
                    if(h.cov.get(i+len-1)) break;
                    span.push_back(src[i+len-1]);
                    const PhraseGroup* g=pt.lookup(span);
                    if(!g) continue;
                    for(int oi=0;oi<(int)g->opts.size();oi++){
                        auto& o=g->opts[oi];
                        float trans=W.pf*logf(o.pf)+W.pb*logf(o.pb)+W.lf*logf(o.lf)+W.lb*logf(o.lb)+W.word*o.tgt_len+W.phrase+W.dist*dist;
                        // quick prune before LM
                        float nscore=h.score+trans;
                        // estimate future of new coverage
                        Mask nc=h.cov; for(int k=0;k<len;k++) nc.set(i+k);
                        float fut=future_cost(nc,L);
                        if(nscore+fut < top-THRESH) continue;
                        array<int,4> nstate; float lmd=lm_phrase(h.last,o.tgt,nstate);
                        Hyp nh; nh.cov=nc; nh.ncov=h.ncov+len; nh.score=nscore+lmd; nh.future=fut; nh.last=nstate; nh.last_end=max(h.last_end,i+len); nh.prev=idx; nh.gid=-1; nh.opt=oi; nh.ss=i; nh.sl=len;
                        // store target for backtrack via gid/opt: need gid
                        nh.gid=(int)(g-pt.groups.data());
                        int ni=arena.size(); arena.push_back(nh); stacks[nh.ncov].push_back(ni);
                    }
                }
            }
        }
    }
    // final stack
    auto& stk=stacks[L];
    if(stk.empty()){
        // fallback greedy monotone identity/word
        string out; for(int w:src){ const PhraseGroup* g=pt.lookup({w}); if(g&&!g->opts.empty()){ for(int x:g->opts[0].tgt){ if(!out.empty())out+=' '; out+=tvocab.i2s[x]; } } else { if(!out.empty())out+=' '; out+=svocab.i2s[w]; } } return out;
    }
    int bi=stk[0]; float bs=arena[bi].score;
    for(int idx:stk){ if(arena[idx].score>bs){bs=arena[idx].score;bi=idx;} }
    // add EOS
    // backtrack
    vector<int> tseq;
    vector<vector<int>> phrev;
    int cur=bi;
    while(cur>0){ Hyp& h=arena[cur]; auto& o=pt.groups[h.gid].opts[h.opt]; use_len[min(15,h.sl)]++; use_tot++; phrev.push_back(o.tgt); cur=h.prev; }
    reverse(phrev.begin(),phrev.end());
    for(auto& p:phrev) for(int x:p) tseq.push_back(x);
    string out; for(int x:tseq){ if(!out.empty())out+=' '; out+=tvocab.i2s[x]; }
    if(out.empty()) out=".";
    return out;
}

// ---------------- phrase table build ----------------
void build_pt(vector<RawPhrase>& phrases, FlatHash<u32>& scount, FlatHash<u32>& tcount){
    unordered_map<u64,int> gidx; gidx.reserve(phrases.size()/2+16);
    pt.groups.reserve(phrases.size()/2+16);
    for(auto& p:phrases){
        u64 sk=pt.hashsrc(p.src);
        float cs=scount.get(sk); if(cs<=0) cs=1;
        u64 tk=pt.hashsrc(p.tgt); float ct=tcount.get(tk); if(ct<=0) ct=1;
        float pf=p.count/cs, pb=p.count/ct;
        float lfl=p.lfl,lbl=p.lbl;
        if(LEXMODE==0){ lfl=0; for(int ej:p.tgt){ float sm=0; for(int fi:p.src) sm+=t_fwd.get(pairkey(fi,ej)); sm/=p.src.size(); lfl+=logf(max(sm,1e-7f)); } lbl=0; for(int fi:p.src){ float sm=0; for(int ej:p.tgt) sm+=t_bwd.get(pairkey(ej,fi)); sm/=p.tgt.size(); lbl+=logf(max(sm,1e-7f)); } }
        PhraseOpt o; o.pf=max(pf,1e-30f); o.pb=max(pb,1e-30f); o.lf=max(expf(max(lfl,-60.0f)),1e-30f); o.lb=max(expf(max(lbl,-60.0f)),1e-30f); o.tgt_len=p.tgt.size(); o.tgt=p.tgt;
        auto it=gidx.find(sk); int gi;
        if(it==gidx.end()){ gi=pt.groups.size(); gidx[sk]=gi; pt.groups.push_back({p.src,{}}); }
        else gi=it->second;
        pt.groups[gi].opts.push_back(move(o));
    }
    // identity options for every source token
    for(int fid=1;fid<(int)svocab.i2s.size();fid++){
        const string& w=svocab.i2s[fid]; int tid=tvocab.get(w);
        vector<int> src={fid}; u64 sk=pt.hashsrc(src);
        auto it=gidx.find(sk); int gi;
        if(it==gidx.end()){ gi=pt.groups.size(); gidx[sk]=gi; pt.groups.push_back({src,{}}); }
        else gi=it->second;
        PhraseOpt o; o.pf=1e-6f;o.pb=1e-6f;o.lf=1e-6f;o.lb=1e-6f;o.tgt_len=1;o.tgt={tid};
        pt.groups[gi].opts.push_back(move(o));
    }
    // sort & prune
    for(auto& g:pt.groups){ sort(g.opts.begin(),g.opts.end(),[](const PhraseOpt&a,const PhraseOpt&b){return a.pf>b.pf;}); if((int)g.opts.size()>TOPK) g.opts.resize(TOPK); }
    pt.build_index();
    fprintf(stderr,"PT groups=%zu\n",pt.groups.size());
}


template<class V> void save_fh(FILE* f, const FlatHash<V>& h){ size_t c=h.capacity(); fwrite(&c,sizeof(c),1,f); fwrite(h.keys.data(),sizeof(u64),c,f); fwrite(h.ctrl.data(),1,c,f); fwrite(h.vals.data(),sizeof(V),c,f); }
template<class V> void load_fh(FILE* f, FlatHash<V>& h){ size_t c; fread(&c,sizeof(c),1,f); h.init(c); fread(h.keys.data(),sizeof(u64),c,f); fread(h.ctrl.data(),1,c,f); fread(h.vals.data(),sizeof(V),c,f); h.sz=0; for(size_t i=0;i<c;i++) if(h.ctrl[i]) h.sz++; }
void save_vocab(FILE* f, const Vocab& v){ size_t n=v.i2s.size(); fwrite(&n,sizeof(n),1,f); for(auto&s:v.i2s){ size_t l=s.size(); fwrite(&l,sizeof(l),1,f); fwrite(s.data(),1,l,f); } }
void load_vocab(FILE* f, Vocab& v){ size_t n; fread(&n,sizeof(n),1,f); v.i2s.resize(n); v.s2i.reserve(n*2); for(size_t i=0;i<n;i++){ size_t l; fread(&l,sizeof(l),1,f); string s(l,' '); fread(&s[0],1,l,f); v.i2s[i]=s; v.s2i[s]=i; } }
void save_model(const string& p){ FILE* f=fopen(p.c_str(),"wb"); save_vocab(f,svocab); save_vocab(f,tvocab);
    size_t ng=pt.groups.size(); fwrite(&ng,sizeof(ng),1,f);
    for(auto&g:pt.groups){ size_t sl=g.src.size(); fwrite(&sl,sizeof(sl),1,f); fwrite(g.src.data(),sizeof(int),sl,f); size_t no=g.opts.size(); fwrite(&no,sizeof(no),1,f); for(auto&o:g.opts){ fwrite(&o.pf,4,1,f);fwrite(&o.pb,4,1,f);fwrite(&o.lf,4,1,f);fwrite(&o.lb,4,1,f);fwrite(&o.tgt_len,sizeof(int),1,f); size_t tl=o.tgt.size(); fwrite(&tl,sizeof(tl),1,f); fwrite(o.tgt.data(),sizeof(int),tl,f);} }
    save_fh(f,pt.index);
    fwrite(&lm.N,sizeof(int),1,f);
    for(int n=1;n<=lm.N;n++){ save_fh(f,lm.cnt[n]); save_fh(f,lm.ctx[n]); fwrite(&lm.seed[n],sizeof(u64),1,f); fwrite(&lm.D1[n],4,1,f);fwrite(&lm.D2[n],4,1,f);fwrite(&lm.D3[n],4,1,f); }
    fwrite(&lm.uni_total,4,1,f); fwrite(&lm.floorp,4,1,f);
    fclose(f); fprintf(stderr,"model saved %s\n",p.c_str()); }
void load_model(const string& p){ FILE* f=fopen(p.c_str(),"rb"); if(!f){fprintf(stderr,"no model\n");exit(1);} load_vocab(f,svocab); load_vocab(f,tvocab);
    size_t ng; fread(&ng,sizeof(ng),1,f); pt.groups.resize(ng);
    for(auto&g:pt.groups){ size_t sl; fread(&sl,sizeof(sl),1,f); g.src.resize(sl); fread(g.src.data(),sizeof(int),sl,f); size_t no; fread(&no,sizeof(no),1,f); g.opts.resize(no); for(auto&o:g.opts){ fread(&o.pf,4,1,f);fread(&o.pb,4,1,f);fread(&o.lf,4,1,f);fread(&o.lb,4,1,f);fread(&o.tgt_len,sizeof(int),1,f); size_t tl; fread(&tl,sizeof(tl),1,f); o.tgt.resize(tl); fread(o.tgt.data(),sizeof(int),tl,f);} }
    load_fh(f,pt.index);
    fread(&lm.N,sizeof(int),1,f); lm.cnt.resize(lm.N+1); lm.ctx.resize(lm.N+1); lm.seed.resize(lm.N+1); lm.D1.resize(lm.N+1);lm.D2.resize(lm.N+1);lm.D3.resize(lm.N+1);
    for(int n=1;n<=lm.N;n++){ load_fh(f,lm.cnt[n]); load_fh(f,lm.ctx[n]); fread(&lm.seed[n],sizeof(u64),1,f); fread(&lm.D1[n],4,1,f);fread(&lm.D2[n],4,1,f);fread(&lm.D3[n],4,1,f); }
    fread(&lm.uni_total,4,1,f); fread(&lm.floorp,4,1,f); lm.cache.init(1<<22);
    fclose(f); fprintf(stderr,"model loaded %s\n",p.c_str()); }

int main(int argc,char**argv){
    string traindir="/data/train";
    const char* td=getenv("TEST_DIR"); string testdir=td?td:"/data/test";
    const char* od=getenv("OUT"); string outpath=od?od:"/output/predictions.en";
    const char* ud=getenv("USE_DEV"); bool use_dev= ud? atoi(ud):1;
    const char* bm=getenv("BEAM"); if(bm) BEAM=atoi(bm);
    const char* dl=getenv("DISTLIM"); if(dl) DISTLIM=atoi(dl);
    const char* tk=getenv("TOPK"); if(tk) TOPK=atoi(tk);
    const char* ms=getenv("MAXSRC"); if(ms) MAXSRC=atoi(ms);
    const char* th=getenv("THRESH"); if(th) THRESH=atof(th);
    const char* sy=getenv("SYM"); if(sy) SYM=atoi(sy);
    const char* lx=getenv("LEXMODE"); if(lx) LEXMODE=atoi(lx);
    const char* i2=getenv("IBM2ITERS"); if(i2) IBM2ITERS=atoi(i2);
    const char* uh=getenv("USEHMM"); if(uh) USEHMM=atoi(uh);
    const char* hi=getenv("HMMITERS"); if(hi) HMMITERS=atoi(hi);
    const char* wf=getenv("WEIGHTS"); if(wf){ FILE* f=fopen(wf,"r"); if(f){ if(fscanf(f,"%f %f %f %f %f %f %f %f",&W.pf,&W.pb,&W.lf,&W.lb,&W.lm,&W.word,&W.phrase,&W.dist)!=8){} fclose(f);} }
    const char* lim=getenv("LIMIT"); int limit=lim?atoi(lim):0;
    const char* sm=getenv("SAVE_MODEL"); const char* lmenv=getenv("LOAD_MODEL");
    if(lmenv){ load_model(lmenv); tcache.init(1<<23);
        if(getenv("PPL")){ auto rf=readlines("/data/dev/reference.en"); double ll=0; int nt=0; for(auto&l:rf){ auto toks=splitws(l); vector<int> ctx={0,0,0,0}; for(auto&t:toks){ int id=tvocab.lookup(t); if(id<0) id=2; ll+=lm.logprob(ctx,id); ctx.push_back(id); if(ctx.size()>4)ctx.erase(ctx.begin()); nt++; } ll+=lm.logprob(ctx,1); nt++; } fprintf(stderr,"PPL=%.2f tokens=%d\n",exp(-ll/nt),nt); return 0; }
        if(getenv("DIAG")){ size_t tot=0; vector<int> lh(10,0); int single=0; for(auto&g:pt.groups){ tot+=g.opts.size(); if(g.src.size()==1)single++; for(auto&o:g.opts) lh[min(9,o.tgt_len)]++; } fprintf(stderr,"groups=%zu avgopts=%.2f single=%zu\n",pt.groups.size(),(double)tot/pt.groups.size(),single); for(int i=1;i<10;i++) fprintf(stderr,"tgtlen%d=%d\n",i,lh[i]); return 0; }
        auto testsf=readlines(testdir+"/source.de"); vector<vector<int>> test_s; for(auto&l:testsf){auto toks=splitws(l); vector<int> v; for(auto&t:toks){int id=svocab.lookup(t); if(id<0){id=svocab.get(t); tvocab.get(t);} v.push_back(id);} test_s.push_back(move(v));}
        FILE* out=fopen(outpath.c_str(),"w"); int n=test_s.size(); if(limit>0&&limit<n)n=limit; double t0=time(nullptr);
        for(int i=0;i<n;i++){ string r; if(test_s[i].size()>190){for(int w:test_s[i]){if(!r.empty())r+=' ';r+=svocab.i2s[w];}} else r=decode_sentence(test_s[i]); if(r.empty())r="."; fprintf(out,"%s\n",r.c_str()); if(i%1000==0){fprintf(stderr,"dec %d/%d %.0fs\n",i,n,difftime(time(nullptr),t0));fflush(out);} }
        fclose(out); fprintf(stderr,"done %d in %.0fs\n",n,difftime(time(nullptr),t0)); if(getenv("STATS")){ for(int i=1;i<16;i++) fprintf(stderr,"phlen%d=%lld\n",i,use_len[i]); fprintf(stderr,"phrases=%lld\n",use_tot);} return 0; }
    svocab.get("<null>"); tvocab.get("<s>"); tvocab.get("</s>");
    auto sf=readlines(traindir+"/source.de"), tf=readlines(traindir+"/reference.en");
    if(use_dev){ auto ds=readlines("/data/dev/source.de"), dt=readlines("/data/dev/reference.en"); sf.insert(sf.end(),ds.begin(),ds.end()); tf.insert(tf.end(),dt.begin(),dt.end()); }
    auto testsf=readlines(testdir+"/source.de");
    for(auto& l:sf){ auto toks=splitws(l); vector<int> v; for(auto&t:toks) v.push_back(svocab.get(t)); train_s.push_back(move(v)); }
    for(auto& l:tf){ auto toks=splitws(l); vector<int> v; for(auto&t:toks) v.push_back(tvocab.get(t)); train_t.push_back(move(v)); }
    vector<vector<int>> test_s; for(auto& l:testsf){ auto toks=splitws(l); vector<int> v; for(auto&t:toks) v.push_back(svocab.get(t)); test_s.push_back(move(v)); }
    fprintf(stderr,"loaded train=%zu test=%zu svocab=%zu tvocab=%zu\n",train_s.size(),test_s.size(),svocab.i2s.size(),tvocab.i2s.size());
    vector<vector<int>> F,E,F2,E2;
    for(size_t i=0;i<train_s.size();i++){ int l=train_s[i].size(),m=train_t[i].size(); if(l<1||m<1||l>MAXLEN||m>MAXLEN) continue;
        vector<int> f; f.push_back(0); for(int x:train_s[i])f.push_back(x); F.push_back(move(f)); E.push_back(train_t[i]);
        vector<int> f2; f2.push_back(0); for(int x:train_t[i])f2.push_back(x); F2.push_back(move(f2)); E2.push_back(train_s[i]);
    }
    fprintf(stderr,"align pairs=%zu\n",F.size());
    ibm1(F,E,t_fwd,5,svocab.i2s.size(),tvocab.i2s.size());
    ibm1(F2,E2,t_bwd,5,tvocab.i2s.size(),svocab.i2s.size());
    IBM2 m2f(MAXLEN), m2b(MAXLEN); HMM hf, hb;
    if(USEHMM){ hf.train(F,E,t_fwd,HMMITERS,svocab.i2s.size()); hb.train(F2,E2,t_bwd,HMMITERS,tvocab.i2s.size()); }
    else { m2f.train(F,E,t_fwd,IBM2ITERS,svocab.i2s.size()); m2b.train(F2,E2,t_bwd,IBM2ITERS,tvocab.i2s.size()); }
    // alignments for all train sentences (use IBM1 viterbi for long ones)
    vector<vector<pair<int,int>>> aligns(train_s.size());
    for(size_t i=0;i<train_s.size();i++){
        int l=train_s[i].size(),m=train_t[i].size(); if(l<1||m<1) continue;
        vector<int> f; f.push_back(0); for(int x:train_s[i])f.push_back(x);
        vector<int> e=train_t[i];
        auto fwd=USEHMM? hf.align(f,e,t_fwd): m2f.align(f,e,t_fwd);
        vector<int> f2; f2.push_back(0); for(int x:e)f2.push_back(x);
        vector<int> e2=train_s[i];
        auto bwd0=USEHMM? hb.align(f2,e2,t_bwd): m2b.align(f2,e2,t_bwd); // (tgt,src)
        vector<pair<int,int>> bwd; for(auto&p:bwd0) bwd.push_back({p.second,p.first});
        aligns[i]=symmetrize(fwd,bwd,l,m);
    }
    { size_t tot=0; for(auto&a:aligns) tot+=a.size(); fprintf(stderr,"alignment done links=%zu avg=%.2f\n",tot,(double)tot/aligns.size()); }
    { vector<vector<int>>().swap(F); vector<vector<int>>().swap(E); vector<vector<int>>().swap(F2); vector<vector<int>>().swap(E2); }
    vector<RawPhrase> phrases; FlatHash<u32> scount,tcount;
    extract_phrases(aligns,MAXSRC,9,phrases,scount,tcount);
    { vector<vector<pair<int,int>>>().swap(aligns); }
    // LM on target
    int order=5; const char* ordr=getenv("LMORDER"); if(ordr) order=atoi(ordr);
    lm.build(train_t,order,1<<23);
    // extend target vocab with source tokens for copying
    for(int fid=1;fid<(int)svocab.i2s.size();fid++) tvocab.get(svocab.i2s[fid]);
    build_pt(phrases,scount,tcount);
    { vector<RawPhrase>().swap(phrases); scount=FlatHash<u32>(); tcount=FlatHash<u32>(); }
    tcache.init(1<<23);
    if(sm) save_model(sm);
    // decode
    FILE* out=fopen(outpath.c_str(),"w"); if(!out){ fprintf(stderr,"cannot open output\n"); return 1; }
    int n=test_s.size(); if(limit>0&&limit<n) n=limit;
    double t0=time(nullptr);
    for(int i=0;i<n;i++){
        string r;
        if(test_s[i].size()>190){ for(int w:test_s[i]){ if(!r.empty())r+=' '; r+=svocab.i2s[w]; } }
        else r=decode_sentence(test_s[i]);
        if(r.empty()) r=".";
        fprintf(out,"%s\n",r.c_str());
        if(i%500==0){ fprintf(stderr,"decoded %d/%d elapsed=%.0fs\n",i,n,difftime(time(nullptr),t0)); fflush(out); }
    }
    fclose(out);
    fprintf(stderr,"done decoded %d in %.0fs\n",n,difftime(time(nullptr),t0));
    return 0;
}
