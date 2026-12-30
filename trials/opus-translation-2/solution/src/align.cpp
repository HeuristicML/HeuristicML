// Joint bidirectional IBM1 -> HMM word aligner (EM with agreement), symmetrised output.
#include "common.h"
struct Buf{ vector<float> al,an,be,S,tmp,eb,c; };
static float dgm(float x){ float r=0; while(x<6){ r-=1/x; x+=1; } float f=1/(x*x); return r+logf(x)-0.5f/x-f*(1.f/12-f*(1.f/120-f/252)); }
static double fb(int J,int I,const float*em,const float*en,const float*A,const float*A0,float p0,float*gm,float*gn,float*jc,int OFF,Buf&b){
  size_t Z=(size_t)J*I; if(b.al.size()<Z){ b.al.resize(Z); b.an.resize(Z); b.be.resize(Z);} if((int)b.S.size()<I){ b.S.resize(I); b.tmp.resize(I); b.eb.resize(I);} if((int)b.c.size()<J) b.c.resize(J);
  float*al=b.al.data(),*an=b.an.data(),*be=b.be.data(),*S=b.S.data(),*tmp=b.tmp.data(),*eb=b.eb.data(),*c=b.c.data(); double ll=0; float q0=1-p0;
  for(int j=0;j<J;j++){ float*a=al+(size_t)j*I,*n=an+(size_t)j*I; const float*e=em+(size_t)j*I; float s=0;
    if(j==0){ for(int i=0;i<I;i++){ a[i]=e[i]*q0*A0[i]; n[i]=en[0]*p0/I; s+=a[i]+n[i]; } }
    else { const float*pa=a-I,*pn=n-I; for(int i=0;i<I;i++){ S[i]=pa[i]+pn[i]; tmp[i]=0; } for(int k=0;k<I;k++){ float x=S[k]; if(x<1e-12f) continue; const float*r=A+(size_t)k*I; for(int i=0;i<I;i++) tmp[i]+=x*r[i]; }
      for(int i=0;i<I;i++){ a[i]=e[i]*q0*tmp[i]; n[i]=en[j]*p0*S[i]; s+=a[i]+n[i]; } }
    if(s<1e-35f) s=1e-35f; c[j]=s; ll+=log(s); float z=1/s; for(int i=0;i<I;i++){ a[i]*=z; n[i]*=z; } }
  float*bl=be+(size_t)(J-1)*I; for(int i=0;i<I;i++) bl[i]=1;
  for(int j=J-1;j>=0;j--){ float*B=be+(size_t)j*I; const float*a=al+(size_t)j*I,*n=an+(size_t)j*I; float*g=gm+(size_t)j*I; float gs=0; for(int i=0;i<I;i++){ g[i]=a[i]*B[i]; gs+=n[i]*B[i]; } gn[j]=gs;
    if(j==0){ if(jc) for(int i=0;i<I;i++) jc[OFF+i+1]+=g[i]; break; }
    const float*e=em+(size_t)j*I; float z=1/c[j]; for(int i=0;i<I;i++) eb[i]=e[i]*B[i]*q0*z; float nz=p0*en[j]*z; float*P=B-I; const float*pa=a-I,*pn=n-I;
    for(int k=0;k<I;k++){ const float*r=A+(size_t)k*I; float s=0; for(int i=0;i<I;i++) s+=r[i]*eb[i]; P[k]=s+nz*B[k];
      if(jc){ float x=pa[k]+pn[k]; if(x>1e-6f){ float*q=jc+OFF-k; for(int i=0;i<I;i++) q[i]+=x*r[i]*eb[i]; } } } }
  return ll;
}
int main(int argc,char**argv){
  string fs=argv[1],ft=argv[2],fo=argv[3]; int it1=argc>4?atoi(argv[4]):4, itH=argc>5?atoi(argv[5]):5; float p0=argc>6?atof(argv[6]):0.1; float vb=argc>7?atof(argv[7]):0.01; float p0d=argc>8?atof(argv[8]):p0;
  Vocab vf,ve; Corpus F=readCorpus(fs,vf,true),E=readCorpus(ft,ve,true); size_t S=F.size(); int Vf=vf.size(),Ve=ve.size();
  vector<u64> off(S+1,0); for(size_t s=0;s<S;s++) off[s+1]=off[s]+(u64)F[s].size()*E[s].size();
  vector<u32> cell(off[S]); vector<vector<pair<u32,u32>>> occ(Ve); int mx=1; for(size_t s=0;s<S;s++){ mx=max(mx,(int)max(F[s].size(),E[s].size())); for(size_t i=0;i<E[s].size();i++) occ[E[s][i]].push_back({(u32)s,(u32)i}); }
  vector<vector<u32>> fl(Ve); vector<vector<int>> mp(NT,vector<int>(Vf,-1));
  parfor(Ve,16,[&](long e,int t){ auto&m=mp[t]; auto&L=fl[e]; for(auto&o:occ[e]){ auto&f=F[o.first]; u32*c=&cell[off[o.first]+(u64)o.second*f.size()]; for(size_t j=0;j<f.size();j++){ int&x=m[f[j]]; if(x<0){ x=L.size(); L.push_back(f[j]); } c[j]=x; } } for(u32 x:L) m[x]=-1; });
  vector<u64> base(Ve+1,0); for(int e=0;e<Ve;e++) base[e+1]=base[e]+fl[e].size(); size_t P=base[Ve]; cerr<<"pairs "<<P<<" cells "<<off[S]<<" t="<<nowsec()<<"\n";
  vector<float> tfe(P,1.f),tef(P,1.f),nf(Vf,1.f),ne(Ve,1.f); vector<vector<float>> cnt(NT),cnf(NT),cne(NT);
  int OFF=mx+2; vector<vector<double>> J(2,vector<double>(2*OFF+2,1.0)); for(int d=0;d<2;d++) for(int k=0;k<2*OFF+2;k++){ int x=k-OFF; J[d][k]=exp(-0.5*abs(x-1)); }
  vector<vector<float>> A[2],A0[2];
  auto mkA=[&]{ for(int d=0;d<2;d++){ // smooth far jumps by binning
      vector<double> q=J[d]; double t=0; for(double x:q) t+=x; for(double&x:q) x=x/t; const int W=8; 
      for(int sg=-1;sg<=1;sg+=2){ int lo=W; while(lo<OFF){ int hi=min(OFF,lo*3/2+1); double s=0; int n=0; for(int k=lo;k<hi;k++){ s+=q[OFF+sg*k]; n++; } for(int k=lo;k<hi;k++) q[OFF+sg*k]=s/n; lo=hi; } }
      A[d].assign(mx+1,{}); A0[d].assign(mx+1,{}); parfor(mx,1,[&](long z,int){ int I=z+1; auto&M=A[d][I]; M.resize((size_t)I*I); for(int i=0;i<I;i++){ double s=0; for(int k=0;k<I;k++) s+=q[OFF+k-i]+1e-9; for(int k=0;k<I;k++) M[(size_t)i*I+k]=0.95*(q[OFF+k-i]+1e-9)/s+0.05/I; } auto&M0=A0[d][I]; M0.resize(I); double s=0; for(int k=0;k<I;k++) s+=q[OFF+k+1]+1e-9; for(int k=0;k<I;k++) M0[k]=0.95*(q[OFF+k+1]+1e-9)/s+0.05/I; }); } };
  vector<string> outl(S), outl2(S); vector<Buf> bf(NT); vector<vector<float>> e1(NT),e2(NT),g1(NT),g2(NT),n1(NT),n2(NT),h1(NT),h2(NT); vector<vector<float>> jc1(NT),jc2(NT);
  for(int it=0;it<=it1+itH;it++){ bool hmm=it>=it1, last=it==it1+itH; if(hmm) mkA(); if(last) p0=p0d;
    if(!last) for(int t=0;t<NT;t++){ cnt[t].assign(P,0.f); cnf[t].assign(Vf,0.f); cne[t].assign(Ve,0.f);} for(int t=0;t<NT;t++){ jc1[t].assign(2*OFF+2,0.f); jc2[t].assign(2*OFF+2,0.f);} vector<double> ll(NT,0),l2(NT,0);
    vector<vector<double>> dj1(NT,vector<double>(2*OFF+2,0)),dj2=dj1;
    parfor(S,64,[&](long s,int t){ auto&f=F[s]; auto&e=E[s]; int Jn=f.size(),I=e.size(); if(!Jn||!I) return; size_t Z=(size_t)Jn*I; auto&E1=e1[t],&E2=e2[t],&G1=g1[t],&G2=g2[t]; if(E1.size()<Z){ E1.resize(Z);E2.resize(Z);G1.resize(Z);G2.resize(Z);} auto&N1=n1[t],&N2=n2[t],&H1=h1[t],&H2=h2[t]; N1.resize(Jn);H1.resize(Jn);N2.resize(I);H2.resize(I);
      for(int j=0;j<Jn;j++) N1[j]=nf[f[j]]; for(int i=0;i<I;i++) N2[i]=ne[e[i]];
      const u32*c=&cell[off[s]]; for(int i=0;i<I;i++){ u64 b=base[e[i]]; for(int j=0;j<Jn;j++){ u64 p=b+c[i*Jn+j]; E1[(size_t)j*I+i]=tfe[p]; E2[(size_t)i*Jn+j]=tef[p]; } }
      if(!hmm){ for(int j=0;j<Jn;j++){ float s0=N1[j]; float*r=&E1[(size_t)j*I]; for(int i=0;i<I;i++) s0+=r[i]; float z=1/max(s0,1e-30f); for(int i=0;i<I;i++) G1[(size_t)j*I+i]=r[i]*z; H1[j]=N1[j]*z; ll[t]+=log(max(s0,1e-30f)/(I+1)); }
        for(int i=0;i<I;i++){ float s0=N2[i]; float*r=&E2[(size_t)i*Jn]; for(int j=0;j<Jn;j++) s0+=r[j]; float z=1/max(s0,1e-30f); for(int j=0;j<Jn;j++) G2[(size_t)i*Jn+j]=r[j]*z; H2[i]=N2[i]*z; } }
      else { ll[t]+=fb(Jn,I,E1.data(),N1.data(),A[0][I].data(),A0[0][I].data(),p0,G1.data(),H1.data(),last?nullptr:jc1[t].data(),OFF,bf[t]); l2[t]+=fb(I,Jn,E2.data(),N2.data(),A[1][Jn].data(),A0[1][Jn].data(),p0,G2.data(),H2.data(),last?nullptr:jc2[t].data(),OFF,bf[t]); }
      if(!last){ for(int i=0;i<I;i++){ u64 b=base[e[i]]; for(int j=0;j<Jn;j++){ float q=G1[(size_t)j*I+i]*G2[(size_t)i*Jn+j]; if(q>1e-7f) cnt[t][b+c[i*Jn+j]]+=q; } } for(int j=0;j<Jn;j++) cnf[t][f[j]]+=H1[j]; for(int i=0;i<I;i++) cne[t][e[i]]+=H2[i]; 
        if((s&255)==0){ for(int k=0;k<2*OFF+2;k++){ dj1[t][k]+=jc1[t][k]; dj2[t][k]+=jc2[t][k]; jc1[t][k]=jc2[t][k]=0; } } }
      else { // symmetrise
        vector<int> a(Jn,-1),b(I,-1); for(int j=0;j<Jn;j++){ float m=H1[j]; for(int i=0;i<I;i++) if(G1[(size_t)j*I+i]>m){ m=G1[(size_t)j*I+i]; a[j]=i; } } for(int i=0;i<I;i++){ float m=H2[i]; for(int j=0;j<Jn;j++) if(G2[(size_t)i*Jn+j]>m){ m=G2[(size_t)i*Jn+j]; b[i]=j; } }
        vector<char> M(Z,0),U(Z,0); vector<char> cf(Jn,0),ce(I,0); auto set=[&](int j,int i){ M[(size_t)j*I+i]=1; cf[j]=1; ce[i]=1; };
        for(int j=0;j<Jn;j++) if(a[j]>=0){ U[(size_t)j*I+a[j]]=1; } for(int i=0;i<I;i++) if(b[i]>=0){ U[(size_t)b[i]*I+i]=1; if(a[b[i]]==i) set(b[i],i); }
        static const int dx[8]={-1,0,1,0,-1,-1,1,1},dy[8]={0,-1,0,1,-1,1,-1,1}; bool ch=true; while(ch){ ch=false; for(int j=0;j<Jn;j++) for(int i=0;i<I;i++) if(M[(size_t)j*I+i]) for(int d=0;d<8;d++){ int y=j+dy[d],x=i+dx[d]; if(y<0||x<0||y>=Jn||x>=I||M[(size_t)y*I+x]||!U[(size_t)y*I+x]) continue; if(!cf[y]||!ce[x]){ set(y,x); ch=true; } } }
        for(int j=0;j<Jn;j++) if(a[j]>=0&&!cf[j]&&!ce[a[j]]) set(j,a[j]); for(int i=0;i<I;i++) if(b[i]>=0&&!ce[i]&&!cf[b[i]]) set(b[i],i);
        string o; char tb[32]; for(int j=0;j<Jn;j++) for(int i=0;i<I;i++) if(M[(size_t)j*I+i]){ snprintf(tb,32,"%d-%d ",j,i); o+=tb; } outl[s]=o;
        // posterior alignment
        string o2; for(int j=0;j<Jn;j++) for(int i=0;i<I;i++){ float q=0.5f*(G1[(size_t)j*I+i]+G2[(size_t)i*Jn+j]); if(q>0.45f){ snprintf(tb,32,"%d-%d ",j,i); o2+=tb; } } outl2[s]=o2; } });
    double L=0,L2=0; for(int t=0;t<NT;t++){L+=ll[t];L2+=l2[t];} cerr<<(hmm?"hmm":"m1")<<" it "<<it<<" ll "<<L<<" "<<L2<<" t="<<nowsec()<<"\n"; if(last) break;
    parfor((P>>16)+1,1,[&](long b,int){ size_t lo=b<<16,hi=min(P,(size_t)(b+1)<<16); for(int t=1;t<NT;t++) for(size_t i=lo;i<hi;i++) cnt[0][i]+=cnt[t][i]; }); for(int t=1;t<NT;t++){ for(int i=0;i<Vf;i++) cnf[0][i]+=cnf[t][i]; for(int i=0;i<Ve;i++) cne[0][i]+=cne[t][i]; }
    vector<double> sf(Vf,0); vector<u32> nfn(Vf,0); auto&C=cnt[0];
    for(int e=0;e<Ve;e++) for(size_t k=0;k<fl[e].size();k++){ sf[fl[e][k]]+=C[base[e]+k]; nfn[fl[e][k]]++; }
    vector<float> df(Vf); for(int i=0;i<Vf;i++) df[i]=dgm(sf[i]+vb*nfn[i]+1e-6);
    parfor(Ve,64,[&](long e,int){ double s=0; size_t n=fl[e].size(); for(size_t k=0;k<n;k++) s+=C[base[e]+k]; float ds=dgm(s+vb*n+1e-6); for(size_t k=0;k<n;k++){ float x=dgm(C[base[e]+k]+vb); tfe[base[e]+k]=max(expf(x-ds),1e-9f); tef[base[e]+k]=max(expf(x-df[fl[e][k]]),1e-9f); } });
    double s1=0,s2=0; for(float x:cnf[0]) s1+=x; for(float x:cne[0]) s2+=x; for(int i=0;i<Vf;i++) nf[i]=max((cnf[0][i]+0.01)/(s1+0.01*Vf),1e-7); for(int i=0;i<Ve;i++) ne[i]=max((cne[0][i]+0.01)/(s2+0.01*Ve),1e-7);
    if(!hmm&&it+1<it1){ } 
    if(hmm){ for(int k=0;k<2*OFF+2;k++){ double a=0,b=0; for(int t=0;t<NT;t++){ a+=dj1[t][k]+jc1[t][k]; b+=dj2[t][k]+jc2[t][k]; } J[0][k]=a; J[1][k]=b; } }
  }
  ofstream o(fo); for(auto&x:outl) o<<x<<"\n"; ofstream o2(fo+".post"); for(auto&x:outl2) o2<<x<<"\n"; size_t q1=0,q2=0; for(auto&x:outl) q1+=count(x.begin(),x.end(),'-'); for(auto&x:outl2) q2+=count(x.begin(),x.end(),'-'); cerr<<"links gdfa "<<q1<<" post "<<q2<<" t="<<nowsec()<<"\n";
}
