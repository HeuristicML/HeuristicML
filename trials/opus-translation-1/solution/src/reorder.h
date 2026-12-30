// Pairwise source-order model: probability that source word j precedes source word i<j in the translation.
// Cross-fitted count encodings of lexical/class contexts combined by a bagged ensemble of impurity-based trees.
#pragma once
struct SwapModel { static int AI;
  static const int DM=16, NK=12, FT=NK+9; static const int TB=22; // slots per key table
  struct Slot { u32 s[2],n[2]; }; vector<Slot> tab[NK]; float base=0.12f; vector<char> pun;
  struct Node { short f; u8 th; int l,r; float v; }; vector<vector<Node>> trees; vector<array<float,31>> cuts;
  struct Ctx { vector<int> c,w,cs; vector<int> pc; int n; };
  static int db(int d){ return d==1?0:d==2?1:d==3?2:d<=5?3:d<=8?4:5; }
  void prep(const IV&s,Ctx&x) const { x.n=s.size(); x.w=s; x.c.resize(x.n+4); x.pc.assign(x.n+1,0); x.cs.assign(x.n,0); for(int i=0;i<x.n;i++){ x.c[i+2]=clsOf(D.sc,s[i]); bool p=s[i]<(int)pun.size()&&pun[s[i]]; x.pc[i+1]=x.pc[i]+p; x.cs[i]= i==0||(pun[s[i-1]])? s[i] : x.cs[i-1]; } x.c[0]=x.c[1]=198; x.c[x.n+2]=x.c[x.n+3]=199; }
  void keys(const Ctx&x,int i,int j,u64*k) const { int d=db(j-i),p=min(2,x.pc[j]-x.pc[i]); u64 b=d*3+p; const int*c=&x.c[2]; u64 wi=x.w[i],wj=x.w[j]; int n=x.n; auto W=[&](int q)->u64{ return q<0?9999991:q>=n?9999992:(u64)x.w[q]; };
    k[0]=hcomb(hcomb(1,wi),wj)+p; k[1]=hcomb(hcomb(2,wi),c[j]*64+b); k[2]=hcomb(hcomb(3,c[i]*64+b),wj); k[3]=hcomb(hcomb(4,c[i]*64+b),c[j]); k[4]=hcomb(hcomb(hcomb(5,c[i]*256+c[i+1]),c[j]*256+c[j+1]),p); k[5]=hcomb(hcomb(hcomb(6,c[i-1]*256+c[i]),c[j-1]*256+c[j]),p);
    k[6]=hcomb(hcomb(7,wj),c[j+1]*64+b); k[7]=hcomb(hcomb(8,wi),c[i-1]*64+b); k[8]=hcomb(hcomb(9,wj),W(j+1))+b; k[9]=hcomb(hcomb(10,wi),W(i-1))+b; k[10]=hcomb(hcomb(hcomb(11,x.cs[i]),c[i]*256+c[j]),b); k[11]=hcomb(hcomb(hcomb(12,x.cs[i]),wj),b); }
  void feats(const Ctx&x,int i,int j,int fold,float*f) const { u64 k[NK]; keys(x,i,j,k); static const int par[NK]={3,3,3,-1,3,3,2,1,6,7,3,2}; static const int ordk[NK]={3,1,2,4,5,6,7,8,9,10,11,0}; float pr[NK]; 
    for(int q=0;q<NK;q++){ int z=ordk[q]; const Slot&s=tab[z][k[z]>>(64-TB)]; float S=s.s[0]+s.s[1],N=s.n[0]+s.n[1]; if(fold>=0){ S-=s.s[fold]; N-=s.n[fold]; } float p0=par[z]<0?base:pr[par[z]]; pr[z]=(S+4*p0)/(N+4); f[z]=logf((pr[z]+1e-3f)/(1.001f-pr[z])); if(z==0) f[NK]=logf(N+1); if(z==2) f[NK+1]=logf(N+1); }
    f[NK+2]=j-i; f[NK+3]=x.pc[j]-x.pc[i]; int a=i; while(a>0&&!pun[x.w[a-1]])a--; f[NK+4]=i-a; int b=j; while(b+1<x.n&&!pun[x.w[b+1]])b++; f[NK+5]=b-j; f[NK+6]=x.n; float av=0; for(int q=0;q<NK;q++) av+=f[q]; f[NK+7]=av/NK; f[NK+8]=(f[1]+f[2]+f[4]+f[5])/4; }
  void build(int nt){ double t0=nowsec(); int V=D.sv.size(); pun.assign(V,0); for(int i=0;i<V;i++){ bool al=false; for(unsigned char ch:D.sv.w[i]) if(isalnum(ch)||ch>=128) al=true; const string&w=D.sv.w[i]; if(w[0]=='&'&&w.back()==';') al=false; pun[i]=!al; }
    for(int q=0;q<NK;q++) tab[q].assign(1u<<TB,Slot{{0,0},{0,0}}); int n=D.S.size(); auto pos=[&](int k,vector<float>&tp){ int I=D.S[k].size(); tp.assign(I,-1); vector<int> c(I,0); vector<float> s(I,0); for(auto&p:D.AL[AI][k]) if(p.first<I){ s[p.first]+=p.second; c[p.first]++; } for(int i=0;i<I;i++) if(c[i]) tp[i]=s[i]/c[i]; };
    atomic<long> ns(0),nn(0);
    // one thread owns each key table, so counting needs no locks
    parfor(NK,NT,[&](int q,int){ Ctx x; vector<float> tp; u64 k[NK]; long a=0,b=0; auto&T=tab[q]; for(int s=0;s<n;s++){ pos(s,tp); prep(D.S[s],x); int fo=(s/50)&1; for(int i=0;i<x.n;i++) if(tp[i]>=0) for(int j=i+1;j<x.n&&j-i<=DM;j++) if(tp[j]>=0&&tp[i]!=tp[j]){ keys(x,i,j,k); Slot&z=T[k[q]>>(64-TB)]; bool y=tp[i]>tp[j]; z.n[fo]++; z.s[fo]+=y; b++; a+=y; } } if(q==0){ ns=a; nn=b; } },1);
    base=(double)ns/nn; fprintf(stderr,"swap pairs %ld rate %.4f  %.1fs\n",(long)nn,base,nowsec()-t0);
    // sample for the tree ensemble
    int stp=max(1,(int)(nn/5000000)); vector<vector<float>> X(NT); vector<vector<u8>> Y(NT); parfor(n,NT,[&](int s,int t){ Ctx x; vector<float> tp; pos(s,tp); prep(D.S[s],x); int fo=(s/50)&1; u32 r=s*7919; for(int i=0;i<x.n;i++) if(tp[i]>=0) for(int j=i+1;j<x.n&&j-i<=DM;j++) if(tp[j]>=0&&tp[i]!=tp[j]){ r=r*1103515245+12345; if((r>>8)%stp) continue; float f[FT]; feats(x,i,j,fo,f); X[t].insert(X[t].end(),f,f+FT); Y[t].push_back(tp[i]>tp[j]); } },64);
    vector<float> xs; vector<u8> ysAll; for(int t=0;t<NT;t++){ xs.insert(xs.end(),X[t].begin(),X[t].end()); ysAll.insert(ysAll.end(),Y[t].begin(),Y[t].end()); vector<float>().swap(X[t]); } size_t N=ysAll.size(); cuts.resize(FT); vector<u8> Q(N*FT);
    parfor(FT,NT,[&](int f,int){ vector<float> v; for(size_t i=0;i<N;i+=max<size_t>(1,N/100000)) v.push_back(xs[i*FT+f]); sort(v.begin(),v.end()); for(int c=0;c<31;c++) cuts[f][c]=v[(c+1)*v.size()/32]; for(size_t i=0;i<N;i++) Q[i*FT+f]=upper_bound(cuts[f].begin(),cuts[f].end(),xs[i*FT+f])-cuts[f].begin(); },1);
    trees.assign(nt,{}); double ll=0; parfor(nt,NT,[&](int t,int){ mt19937 g(t+11); int BN=min<size_t>(N,600000); vector<u32> id(BN); vector<vector<u8>> LQ(FT,vector<u8>(BN)); vector<u8> ys(BN); { vector<u32> smp(BN); for(auto&x:smp) x=g()%N; sort(smp.begin(),smp.end()); for(int i=0;i<BN;i++){ id[i]=i; ys[i]=ysAll[smp[i]]; const u8*src=&Q[(size_t)smp[i]*FT]; for(int f=0;f<FT;f++) LQ[f][i]=src[f]; } } auto&T=trees[t]; function<int(int,int,int)> grow=[&](int a,int b,int dep)->int{ int me=T.size(); T.push_back({-1,0,0,0,0}); long s=0; for(int i=a;i<b;i++) s+=ys[id[i]]; double n0=b-a; T[me].v=(s+2*base)/(n0+2); if(dep>=13||b-a<60||s==0||s==b-a) return me; double bg=1e-9; int bf=-1,bt=0; int fs[FT]; iota(fs,fs+FT,0); for(int q=0;q<7;q++) swap(fs[q],fs[q+g()%(FT-q)]);
        for(int q=0;q<7;q++){ int f=fs[q]; int hn[32]={0},hs[32]={0}; for(int i=a;i<b;i++){ u8 v=LQ[f][id[i]]; hn[v]++; hs[v]+=ys[id[i]]; } double ln=0,ls=0; for(int c=0;c<31;c++){ ln+=hn[c]; ls+=hs[c]; double rn=n0-ln,rs=s-ls; if(ln<20||rn<20) continue; double gg=ls*ls/ln+rs*rs/rn-(double)s*s/n0; if(gg>bg){ bg=gg; bf=f; bt=c; } } }
        if(bf<0) return me; auto mid=partition(id.begin()+a,id.begin()+b,[&](u32 i){ return LQ[bf][i]<=bt; })-id.begin(); T[me].f=bf; T[me].th=bt; int l=grow(a,mid,dep+1); int r=grow(mid,b,dep+1); T[me].l=l; T[me].r=r; return me; }; grow(0,id.size(),0); },1);
    // resubstitution quality on a slice (cross-fitted inputs)
    double b0=0; size_t M=min<size_t>(N,200000),cc=0; for(size_t i=0;i<M;i++){ float p=pred(&Q[(N-1-i)*FT]); u8 y=ysAll[N-1-i]; ll-=log(y?p:1-p); b0-=log(y?base:1-base); cc+=(p>0.5)==y; } fprintf(stderr,"swap model: samples %zu log-loss %.4f (prior %.4f) acc %.4f  %.1fs\n",N,ll/M,b0/M,(double)cc/M,nowsec()-t0); }
  float pred(const u8*q) const { float s=0; for(auto&T:trees){ int k=0; while(T[k].f>=0) k=q[T[k].f]<=T[k].th?T[k].l:T[k].r; s+=T[k].v; } return s/trees.size(); }
  // matrix of log-odds: out[i*DM + (j-i-1)]
  void apply(const IV&s,vector<float>&o) const { Ctx x; prep(s,x); int n=x.n; o.assign(n*DM,0); float f[FT]; u8 q[FT]; for(int i=0;i<n;i++) for(int j=i+1;j<n&&j-i<=DM;j++){ feats(x,i,j,-1,f); for(int z=0;z<FT;z++) q[z]=upper_bound(cuts[z].begin(),cuts[z].end(),f[z])-cuts[z].begin(); float p=min(0.995f,max(0.005f,pred(q))); o[i*DM+j-i-1]=logf(p/(1-p)); } }
};
int SwapModel::AI=0; static SwapModel SW; static bool useSW=false;
