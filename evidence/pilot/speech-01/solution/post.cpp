// Post-filter and align the two independent resolution estimates.
#include "pitch.h"
constexpr int Q=256;
struct Sums {
 double a,b,c,d,e;
 void add(Sums s,float w=1){a+=s.a*w;b+=s.b*w;c+=s.c*w;d+=s.d*w;e+=s.e*w;}
 Sums operator-(const Sums &s)const{return {a-s.a,b-s.b,c-s.c,d-s.d,e-s.e};}
 float re()const{return (2*c)/(a+b+1.e-10f);}
 float im()const{return (2*d)/(a+b+1.e-10f);}
 float rel()const{return (b-a)/(a+b+1.e-10f);}
 float gap()const{return sqrt(e/(a+b+1.e-10f));}
};
struct Regression {
 int P=0;vector<double>a,b;vf coef;long n=0;
 Regression():a(Q*Q),b(Q){}
 void add(int p,const cx *z,cx t,float weight){
  P=p;n++;
  for(int j=0;j<p;j++){
   b[j]+=weight*dot(z[j],t);
   float u=weight*z[j].real(),v=weight*z[j].imag();
   #pragma omp simd
   for(int k=0;k<=j;k++)a[j*Q+k]+=u*z[k].real()+v*z[k].imag();
  }
 }
 void combine(const Regression&r){n+=r.n;P=max(P,r.P);for(int j=0;j<Q;j++){b[j]+=r.b[j];for(int k=0;k<Q;k++)a[j*Q+k]+=r.a[j*Q+k];}}
 void solve(double ridge){
  cerr<<"fitting "<<n<<" x "<<P<<" regression\n";
  double scale=a[0];coef.resize(P);
  for(int i=0;i<P;i++)a[i*Q+i]+=ridge*(a[i*Q+i]+.05*scale);
  for(int i=0;i<P;i++){
   double x=sqrt(a[i*Q+i]);if(!(x>0))throw runtime_error("scatter");
   b[i]/=x;for(int j=i+1;j<P;j++)a[j*Q+i]/=x;
   for(int j=i+1;j<P;j++){
    double m=a[j*Q+i];b[j]-=b[i]*m;
    for(int k=i+1;k<=j;k++)a[j*Q+k]-=m*a[k*Q+i];
   }
   a[i*Q+i]=x;
  }
  for(int i=P-1;i>=0;i--){
   for(int j=i+1;j<P;j++)b[i]-=coef[j]*a[j*Q+i];
   coef[i]=b[i]/a[i*Q+i];
  }
  for(int i=0;i<P;i++)if(i<12)cerr<<i<<":"<<coef[i]<<" ";cerr<<endl;
 }
 cx pred(int p,const cx *z)const{
  float a=0,b=0;
  for(int j=0;j<p;j++){a+=coef[j]*z[j].real();b+=coef[j]*z[j].imag();}
  return cx(a,b);
 }
};
struct Estimate {
 vf diff;float lam,co;
 void load(string name,int n){
  ifstream is(name,ios::binary);diff.resize(n);is.read((char*)&lam,4);is.read((char*)&co,4);is.read((char*)diff.data(),diff.size()*4);
  if(!is)throw runtime_error("read failed");
 }
};
struct Multi {
 vf h,v;float lc,co,alpha;
 void load(const Wave&w,string dir1,string dir2){
  Estimate a,b;int n=w.x.size();a.load(dir1+"/"+w.name+".tmp",n);b.load(dir2+"/"+w.name+".tmp",n);
  float s=inner_product(a.diff.begin(),a.diff.end(),b.diff.begin(),0.)<0?-1:1;
  alpha=cl(.59f+1.35f*(a.lam-b.lam)+1.25f*(a.co-b.co),.18f,.91f);
  h.resize(n);v.resize(n);
  for(int i=0;i<n;i++){
   v[i]=a.diff[i]-s*b.diff[i];h[i]=a.diff[i]-(1-alpha)*v[i];
  }
  lc=.5f*(a.lam+b.lam);co=.5f*(a.co+b.co);
 }
};
struct Cell {cx x,h,v;Sums s;};
void filter(const Wave&w,const Multi&g,Regression&r,bool train,vf&out){
 int T=w.T,n=w.x.size();
 vector<array<Cell,K>> z(T);
 vector<array<Sums,K+1>> a(T);
 vf f1(n),f2(n);
 for(int i=0;i<n;i++)f1[i]=.5f*(w.x[i]+g.h[i]),f2[i]=w.x[i]-f1[i];
 auto p=cleanPitch(f1,T),q=cleanPitch(f2,T);
 for(int t=0;t<T;t++){
  ST x,h,v;ft.fft(w.x,t,x);ft.fft(g.h,t,h);ft.fft(g.v,t,v);
  for(int k=0;k<K;k++){
   Sums s{norm(x[k]),norm(h[k]),dot(x[k],h[k]),imag(conj(x[k])*h[k]),norm(v[k])};z[t][k]={x[k],h[k],v[k],s};
   a[t][k+1]=a[t][k];a[t][k+1].add(s);
  }
 }
 vf cnt(n);out.resize(n);
 int sign=1;
 if(train){double s=0;for(int i=0;i<n;i++)s+=(w.a[i]-w.b[i])*g.h[i];sign=s>=0?1:-1;}
 Rng rng(7259);cx u[Q];
 for(int t=0;t<T;t++){
  if(train&&rng(3))continue;
  ST y,x;
  if(train){ft.fft(w.a,t,y);ft.fft(w.x,t,x);}
  Sums total={};for(int i=max(0,t-4);i<=min(T-1,t+4);i++)total.add(a[i][K]);
  for(int k=0;k<K;k++){
   auto &cell=z[t][k];cx X=cell.x,H=cell.h,V=cell.v,I=cx(-X.imag(),X.real());auto s=cell.s;
   float E=s.a+s.b;
   if(E<5.e-7f){y[k]=H;continue;}
   float sampling=cl(.035f+.5f*sqrt(E),.03f,.85f);
   if(train&&rng.fr()>sampling)continue;
   auto region=[&](int time,int bins){Sums b={};for(int j=max(0,t-time);j<=min(T-1,t+time);j++)b.add(a[j][min(K,k+bins+1)]-a[j][max(0,k-bins)]);return b;};
   auto m=region(1,1),l=region(3,3),j=region(7,1);
   float F=k*df;
   float p1=p[t].f>0?p[t].conf*expkernel((F-harm(F,p[t].f)*p[t].f)/(17+.008f*F)):0;
   float p2=q[t].f>0?q[t].conf*expkernel((F-harm(F,q[t].f)*q[t].f)/(17+.008f*F)):0;
   float hgap=p1-p2;
   float level=cl(lg(E)*.18f,-1.5f,1);
   float bases[]={1,s.rel(),m.rel(),s.re()*s.re(),sq(m.re()),sq(l.re()),sq(j.re()),s.re()*m.re(),s.re()*l.re(),cl(m.gap()),cl(l.gap()),level,g.co,p1+p2,hgap*s.re(),p[t].conf+q[t].conf,F/3000.f,cl(E/(m.a+m.b+1.e-8f)),abs(s.im())};
   cx b[]={H,V,X*s.re(),I*s.im(),X*m.re(),I*m.im(),X*l.re(),X*j.re(),X*total.re(),X*hgap,X*(p[t].conf-q[t].conf)};
   int count=0;for(auto h:bases)for(auto z:b)u[count++]=h*z;
   u[count++]=V*(g.alpha-.5f);u[count++]=X*s.re()*cl(s.gap());u[count++]=H*cl(s.gap());u[count++]=I*l.im();u[count++]=I*j.im();
   u[count++]=V*s.rel();u[count++]=X*a[t][K].re();
   assert(count<=Q);
   if(train)r.add(count,u,(2.f*y[k]-x[k])*float(sign),1.f/sampling);
   else {
    cx h=r.pred(count,u);
    if(norm(h-H)>E*.81f)h=H;
    y[k]=h;
   }
  }
  if(!train)ft.add(y,t,out,cnt);
 }
 if(!train)for(int i=0;i<n;i++)out[i]/=cnt[i];
}
vector<string> names(string root){vector<string> a;for(auto &p:filesystem::directory_iterator(root+"/input"))if(p.path().extension()==".wav")a.push_back(p.path().stem());sort(a.begin(),a.end());return a;}
int main(int argc,char**argv){
 ft.init();pitch_init();Regression r;
 string dir1=argv[1],dir2=argv[2],root=getenv("TEST_DIR");
 // Fit real coefficients of a bank of complex spectrogram estimators
 // by regularized least squares on a small, fixed development subset.
 auto v=names("/data/dev");
 #pragma omp parallel for ordered schedule(dynamic)
 for(int i=0;i<240;i++){
  Wave w;w.load("/data/dev",v[i],true);Multi h;
  h.load(w,dir1+"-calib",dir2+"-calib");vf out;Regression part;filter(w,h,part,true,out);
  #pragma omp ordered
  r.combine(part);
 }
 r.solve(.00018);timeit("fit postfilter");v=names(root);
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<v.size();i++){
  Wave w;w.load(root,v[i],false);Multi g;
  g.load(w,dir1+"-eval",dir2+"-eval");vf out;filter(w,g,r,false,out);
  int n=w.x.size();vf ans(2*n);
  for(int j=0;j<n;j++){
   float diff=g.h[j]+1.17f*(out[j]-g.h[j]);
   if(!isfinite(diff))diff=0;
   ans[j]=.5f*w.scale*(w.x[j]+diff);
   ans[j+n]=.5f*w.scale*(w.x[j]-diff);
  }
  ofstream os("/output/"+w.name+".f32",ios::binary);os.write((char*)ans.data(),8*n);
  if(!os)throw runtime_error("output write failed");
 }
 timeit("finished");
}
