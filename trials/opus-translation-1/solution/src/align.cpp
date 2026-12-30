// Bidirectional HMM word alignment trained by EM with posterior agreement; outputs symmetrised links.
#include "common.h"
struct Sent{ int I,J; size_t off; };
static float digammaExp(double x){ // exp(digamma(x))
  if(x<=1e-9) return 0; double r=0; while(x<6){ r-=1/x; x+=1; } double f=1/(x*x); r+=log(x)-0.5/x-f*(1.0/12-f*(1.0/120-f/252)); return exp(r); }
int main(int argc,char**argv){
  // align src trg out [m1iters hmmiters]
  string fs=argv[1],ft=argv[2],fo=argv[3]; int M1=argc>4?atoi(argv[4]):5,HM=argc>5?atoi(argv[5]):6; double alpha=argc>6?atof(argv[6]):0.01; int agree=argc>7?atoi(argv[7]):1; string mode=argc>8?argv[8]:"gdfa";
  double t0=nowsec(); auto S=readCorpus(fs),T=readCorpus(ft); int n=S.size();
  Vocab vs,vt; vs.add("<null>"); vt.add("<null>");
  vector<vector<int>> s(n),t(n); vector<Sent> se(n); size_t off=0;
  for(int k=0;k<n;k++){ s[k].push_back(0); for(auto&w:S[k]) s[k].push_back(vs.add(w)); t[k].push_back(0); for(auto&w:T[k]) t[k].push_back(vt.add(w)); se[k]={(int)S[k].size(),(int)T[k].size(),off}; off+=(size_t)s[k].size()*t[k].size(); }
  int Vs=vs.size(),Vt=vt.size(); vector<u32> idx(off);
  // occurrences by source word
  vector<vector<pair<int,int>>> occ(Vs); for(int k=0;k<n;k++) for(int i=0;i<(int)s[k].size();i++) occ[s[k][i]].push_back({k,i});
  vector<u32> cnt(Vs+1,0); 
  parfor(Vs,NT,[&](int f,int){ static thread_local vector<int> last; if((int)last.size()<Vt) last.assign(Vt,-1); u32 c=0; for(auto&o:occ[f]) for(int e:t[o.first]) if(last[e]!=f){ last[e]=f; c++; } cnt[f]=c; },1);
  vector<size_t> st(Vs+1,0); for(int f=0;f<Vs;f++) st[f+1]=st[f]+cnt[f]; size_t P=st[Vs]; vector<int> pe(P);
  parfor(Vs,NT,[&](int f,int){ static thread_local vector<int> last,id; if((int)last.size()<Vt){ last.assign(Vt,-1); id.assign(Vt,0);} u32 c=0; for(auto&o:occ[f]){ int k=o.first; size_t b=se[k].off+(size_t)o.second*t[k].size(); for(size_t j=0;j<t[k].size();j++){ int e=t[k][j]; if(last[e]!=f){ last[e]=f; id[e]=c; pe[st[f]+c]=e; c++; } idx[b+j]=st[f]+id[e]; } } },1);
  fprintf(stderr,"align: sents %d cells %zu pairs %zu  %.1fs\n",n,off,P,nowsec()-t0);
  // t1 = p(e|f), t2 = p(f|e)
  vector<float> t1(P),t2(P); for(size_t i=0;i<P;i++){ t1[i]=1.0f/Vt; t2[i]=1.0f/Vs; }
  vector<vector<float>> c1(NT,vector<float>(P)),c2(NT,vector<float>(P));
  int maxL=0; for(auto&x:se) maxL=max(maxL,max(x.I,x.J)); const int DM=60; 
  vector<double> j1(2*DM+1,1.0),j2(2*DM+1,1.0),i1(DM+1,1.0),i2(DM+1,1.0); // jumps and initial positions
  for(int d=-DM;d<=DM;d++){ double v=pow(0.75,abs(d-1))+1e-3; j1[d+DM]=j2[d+DM]=v; } for(int d=0;d<=DM;d++) i1[d]=i2[d]=pow(0.7,d)+1e-3;
  double p0a=0.1,p0b=0.1;
  auto mstep=[&](bool vb){
    parfor(256,NT,[&](int b,int){ size_t lo=P*b/256,hi=P*(b+1)/256; for(int th=1;th<NT;th++) for(size_t i=lo;i<hi;i++){ c1[0][i]+=c1[th][i]; c2[0][i]+=c2[th][i]; } },1);
    vector<float>&a=c1[0],&b=c2[0];
    parfor(Vs,NT,[&](int f,int){ double z=0; size_t nn=st[f+1]-st[f]; for(size_t i=st[f];i<st[f+1];i++) z+=a[i]; if(vb){ float dz=digammaExp(z+alpha*nn); for(size_t i=st[f];i<st[f+1];i++) t1[i]=max(1e-9f,digammaExp(a[i]+alpha)/max(dz,1e-20f)); } else for(size_t i=st[f];i<st[f+1];i++) t1[i]=max(1e-9f,(float)(a[i]/max(z,1e-20))); },64);
    vector<double> z(Vt,0); vector<int> nn(Vt,0); for(size_t i=0;i<P;i++){ z[pe[i]]+=b[i]; nn[pe[i]]++; } vector<float> dz(Vt); for(int e=0;e<Vt;e++) dz[e]=vb?digammaExp(z[e]+alpha*nn[e]):z[e];
    parfor(256,NT,[&](int q,int){ size_t lo=P*q/256,hi=P*(q+1)/256; for(size_t i=lo;i<hi;i++) t2[i]=max(1e-9f,(vb?digammaExp(b[i]+alpha):b[i])/max(dz[pe[i]],1e-20f)); },1);
    parfor(NT*64,NT,[&](int q,int){ int th=q/64,r=q%64; size_t lo=P*r/64,hi=P*(r+1)/64; memset(&c1[th][lo],0,(hi-lo)*4); memset(&c2[th][lo],0,(hi-lo)*4); },1);
  };
  for(int it=0;it<M1;it++){
    vector<double> ll(NT,0);
    parfor(n,NT,[&](int k,int th){ int I=se[k].I,J=se[k].J; if(!I||!J) return; const u32*x=&idx[se[k].off]; int W=J+1; 
      vector<float> g1(W*(I+1)),g2(W*(I+1));
      for(int j=1;j<=J;j++){ double z=0; for(int i=0;i<=I;i++) z+=(i?0.9/I:0.1)*t1[x[i*W+j]]; ll[th]+=log(z); for(int i=0;i<=I;i++) g1[i*W+j]=(i?0.9/I:0.1)*t1[x[i*W+j]]/z; }
      for(int i=1;i<=I;i++){ double z=0; for(int j=0;j<=J;j++) z+=(j?0.9/J:0.1)*t2[x[i*W+j]]; for(int j=0;j<=J;j++) g2[i*W+j]=(j?0.9/J:0.1)*t2[x[i*W+j]]/z; }
      for(int i=0;i<=I;i++) for(int j=0;j<=J;j++){ if(i) if(j){ float a=g1[i*W+j],b=g2[i*W+j]; c1[th][x[i*W+j]]+=a; c2[th][x[i*W+j]]+=b; } else c2[th][x[i*W+j]]+=g2[i*W+j]; else if(j) c1[th][x[j]]+=g1[j]; }
    },64);
    mstep(false); double L=0; for(double v:ll) L+=v; fprintf(stderr,"m1 %d ll %.1f  %.1fs\n",it,L,nowsec()-t0);
  }
  // HMM
  vector<vector<float>> tr1(maxL+1),tr2(maxL+1); vector<vector<float>> in1(maxL+1),in2(maxL+1);
  auto mk=[&](vector<vector<float>>&tr,vector<vector<float>>&in,const vector<double>&jj,const vector<double>&ii){
    parfor(maxL,NT,[&](int l,int){ int I=l+1; tr[I].assign(I*I,0); in[I].assign(I,0); double z=0; for(int i=0;i<I;i++) z+=ii[min(i,DM)]; for(int i=0;i<I;i++) in[I][i]=ii[min(i,DM)]/z; for(int a=0;a<I;a++){ double q=0; for(int b=0;b<I;b++) q+=jj[max(-DM,min(DM,b-a))+DM]; for(int b=0;b<I;b++) tr[I][a*I+b]=0.99*jj[max(-DM,min(DM,b-a))+DM]/q+0.01/I; } },1); };
  struct WS{ vector<float> a,an,b,g; vector<float> jc; vector<double> ic; double p0c=0,totc=0,ll=0; vector<float> em; };
  // generic forward-backward: L states (positions), M observations. em[m*L+l], emn[m]
  auto fb=[&](int L,int M,const float*em,const float*emn,const vector<float>&tr,const vector<float>&in,double p0,WS&w,float*gam,float*gamn){
    w.a.assign(M*L,0); w.an.assign(M*L,0); w.b.assign(L*2,1.0f); vector<float> scale(M); float q0=p0,q1=1-p0;
    float*A=w.a.data(),*N=w.an.data(); double ll=0; 
    for(int m=0;m<M;m++){ float*am=A+m*L,*nm=N+m*L; const float*e=em+m*L;
      if(m==0) for(int l=0;l<L;l++){ am[l]=in[l]*q1*e[l]; nm[l]=in[l]*q0*emn[0]; }
      else { float*ap=A+(m-1)*L,*np=N+(m-1)*L; for(int k=0;k<L;k++){ float v=(ap[k]+np[k]); nm[k]=v*q0*emn[m]; v*=q1; const float*tt=&tr[k*L]; for(int l=0;l<L;l++) am[l]+=v*tt[l]; } for(int l=0;l<L;l++) am[l]*=e[l]; }
      float z=0; for(int l=0;l<L;l++) z+=am[l]+nm[l]; z=max(z,1e-30f); float iz=1/z; for(int l=0;l<L;l++){ am[l]*=iz; nm[l]*=iz; } scale[m]=iz; ll+=log(z); }
    w.ll+=ll; vector<float> bt(L,1.0f),bn(L,1.0f),x(L);
    for(int m=M-1;m>=0;m--){ float*am=A+m*L,*nm=N+m*L; const float*e=em+m*L; float sn=0; for(int l=0;l<L;l++){ gam[m*L+l]=am[l]*bt[l]; sn+=nm[l]*bn[l]; } gamn[m]=sn; w.p0c+=sn; w.totc+=1;
      if(m==0){ for(int l=0;l<L;l++) w.ic[min(l,DM)]+=am[l]*bt[l]+nm[l]*bn[l]; break; }
      for(int l=0;l<L;l++) x[l]=e[l]*bt[l]*scale[m]*q1; float*ap=A+(m-1)*L,*np=N+(m-1)*L; 
      for(int k=0;k<L;k++){ const float*tt=&tr[k*L]; float pv=ap[k]+np[k]; float s=0; float*jc=&w.jc[maxL-k]; for(int l=0;l<L;l++){ float v=tt[l]*x[l]; s+=v; jc[l]+=v*pv; } float nb=s+q0*emn[m]*scale[m]*bn[k]; bn[k]=nb; bt[k]=nb; } }
  };
  vector<WS> w1(NT),w2(NT);
  auto post=[&](int k,int th,vector<float>&g1,vector<float>&g2,vector<float>&n1,vector<float>&n2,bool&ok){ // g1[j*I+i] p(a_j=i), g2[i*J+j]
      int I=se[k].I,J=se[k].J; ok=I&&J; if(!ok) return; const u32*x=&idx[se[k].off]; int W=J+1; vector<float> em(I*J),en(max(I,J)); g1.resize(I*J); g2.resize(I*J); n1.resize(J); n2.resize(I);
      for(int j=0;j<J;j++){ for(int i=0;i<I;i++) em[j*I+i]=t1[x[(i+1)*W+j+1]]; en[j]=t1[x[j+1]]; }
      fb(I,J,em.data(),en.data(),tr1[I],in1[I],p0a,w1[th],g1.data(),n1.data());
      for(int i=0;i<I;i++){ for(int j=0;j<J;j++) em[i*J+j]=t2[x[(i+1)*W+j+1]]; en[i]=t2[x[(i+1)*W]]; }
      fb(J,I,em.data(),en.data(),tr2[J],in2[J],p0b,w2[th],g2.data(),n2.data()); };
  auto resetW=[&](vector<WS>&w){ for(auto&x:w){ x.jc.assign(2*maxL+2,0); x.ic.assign(DM+1,0); x.p0c=x.totc=x.ll=0; } };
  for(int it=0;it<HM;it++){
    mk(tr1,in1,j1,i1); mk(tr2,in2,j2,i2); resetW(w1); resetW(w2);
    parfor(n,NT,[&](int k,int th){ vector<float> g1,g2,n1,n2; bool ok; post(k,th,g1,g2,n1,n2,ok); if(!ok) return; int I=se[k].I,J=se[k].J,W=J+1; const u32*x=&idx[se[k].off]; vector<float>&a=c1[th],&b=c2[th];
      if(agree){ vector<float> r(J,0),c(I,0); for(int i=0;i<I;i++) for(int j=0;j<J;j++){ float q=g1[j*I+i]*g2[i*J+j]; if(agree==2) q=sqrtf(q); u32 id=x[(i+1)*W+j+1]; a[id]+=q; b[id]+=q; r[j]+=q; c[i]+=q; } for(int j=0;j<J;j++) a[x[j+1]]+=max(0.0f,1-r[j]); for(int i=0;i<I;i++) b[x[(i+1)*W]]+=max(0.0f,1-c[i]); }
      else { for(int i=0;i<I;i++) for(int j=0;j<J;j++){ u32 id=x[(i+1)*W+j+1]; a[id]+=g1[j*I+i]; b[id]+=g2[i*J+j]; } for(int j=0;j<J;j++) a[x[j+1]]+=n1[j]; for(int i=0;i<I;i++) b[x[(i+1)*W]]+=n2[i]; }
    },32);
    mstep(alpha>0);
    auto upd=[&](vector<WS>&w,vector<double>&jj,vector<double>&ii,double&p0){ fill(jj.begin(),jj.end(),0.5); fill(ii.begin(),ii.end(),0.5); double pc=0,tc=0; for(auto&x:w){ for(int d=0;d<2*maxL+2;d++){ int dd=d-maxL; jj[max(-DM,min(DM,dd))+DM]+=x.jc[d]; } for(int d=0;d<=DM;d++) ii[d]+=x.ic[d]; pc+=x.p0c; tc+=x.totc; } p0=max(0.02,min(0.3,pc/tc)); 
      // clamp tails share mass
      };
    upd(w1,j1,i1,p0a); upd(w2,j2,i2,p0b); double l1=0,l2=0; for(int q=0;q<NT;q++){ l1+=w1[q].ll; l2+=w2[q].ll; }
    fprintf(stderr,"hmm %d ll %.1f %.1f p0 %.3f %.3f  %.1fs\n",it,l1,l2,p0a,p0b,nowsec()-t0);
  }
  mk(tr1,in1,j1,i1); mk(tr2,in2,j2,i2); resetW(w1); resetW(w2);
  vector<string> out(n); atomic<long> nl(0),us(0),ut(0);
  double thr=mode[0]=='p'?atof(mode.c_str()+1):0;
  parfor(n,NT,[&](int k,int th){ vector<float> g1,g2,n1,n2; bool ok; post(k,th,g1,g2,n1,n2,ok); if(!ok) return; int I=se[k].I,J=se[k].J; vector<char> A(I*J,0);
    if(mode[0]=='p'){ for(int i=0;i<I;i++) for(int j=0;j<J;j++) if(sqrtf(g1[j*I+i]*g2[i*J+j])>thr) A[i*J+j]=1; }
    else { // posterior-maximal links in each direction then grow-diag-final-and
      vector<char> F(I*J,0),B(I*J,0),U(I*J,0); vector<char> ri(I,0),rj(J,0);
      for(int j=0;j<J;j++){ int b=-1; float bv=n1[j]; for(int i=0;i<I;i++) if(g1[j*I+i]>bv){ bv=g1[j*I+i]; b=i; } if(b>=0) F[b*J+j]=1; }
      for(int i=0;i<I;i++){ int b=-1; float bv=n2[i]; for(int j=0;j<J;j++) if(g2[i*J+j]>bv){ bv=g2[i*J+j]; b=j; } if(b>=0) B[i*J+b]=1; }
      for(int q=0;q<I*J;q++){ U[q]=F[q]|B[q]; A[q]=F[q]&B[q]; if(A[q]){ ri[q/J]=1; rj[q%J]=1; } }
      static const int di[8]={-1,0,1,0,-1,-1,1,1},dj[8]={0,-1,0,1,-1,1,-1,1}; bool ch=true; while(ch){ ch=false; for(int i=0;i<I;i++) for(int j=0;j<J;j++) if(A[i*J+j]) for(int d=0;d<8;d++){ int a=i+di[d],b=j+dj[d]; if(a<0||b<0||a>=I||b>=J||A[a*J+b]||!U[a*J+b]) continue; if(!ri[a]||!rj[b]){ A[a*J+b]=1; ri[a]=rj[b]=1; ch=true; } } }
      for(int pass=0;pass<2;pass++){ auto&X=pass?B:F; for(int i=0;i<I;i++) for(int j=0;j<J;j++) if(X[i*J+j]&&!ri[i]&&!rj[j]){ A[i*J+j]=1; ri[i]=rj[j]=1; } }
    }
    string o; vector<char> ri(I,0),rj(J,0); for(int i=0;i<I;i++) for(int j=0;j<J;j++) if(A[i*J+j]){ if(!o.empty()) o+=' '; o+=to_string(i)+"-"+to_string(j); nl++; ri[i]=rj[j]=1; } for(char c:ri) us+=!c; for(char c:rj) ut+=!c; out[k]=o; },32);
  ofstream of(fo); for(auto&o:out) of<<o<<"\n"; long ts=0,tt=0; for(auto&x:se){ ts+=x.I; tt+=x.J; }
  fprintf(stderr,"links %ld unaligned src %.3f trg %.3f  %.1fs\n",(long)nl,(double)us/ts,(double)ut/tt,nowsec()-t0);
}
