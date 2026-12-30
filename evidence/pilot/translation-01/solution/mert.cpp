// Direct minimum-error-rate tuning. Enumerate changes of the argmax on a line.
#include "score.h"
struct Stats {
  int n[8]={};
  Stats& operator+=(const Stats&b){for(int k=0;k<8;k++)n[k]+=b.n[k];return *this;}
  Stats operator-(const Stats&b)const{Stats t;for(int k=0;k<8;k++)t.n[k]=n[k]-b.n[k];return t;}
  double bleu(double reflen)const{
    double r=1.;for(int i=0;i<8;i+=2)r*=double(n[i+1])/max(1,n[i]);
    double bp=(n[0]<reflen?exp(1-reflen/max(1,n[0])):1.);
    return 100.*sqrt(sqrt(r))*bp;
  }
};
struct Ref {
 unordered_map<U,pair<int,int>,Hasher> counts;
 void init(const V&t){for(int i=0;i<t.size();i++){U h=0;for(int j=i;j<min<int>(i+4,t.size());j++)counts[h=append(h,t[j])].first++;}}
 Stats calc(const V&t){
   Stats b;
   for(auto&x:counts)x.second.second=0;
   for(int i=0;i<t.size();i++){U h=0;for(int j=i;j<min<int>(i+4,t.size());j++){
     h=append(h,t[j]);int k=(j-i)*2;b.n[k]++;auto it=counts.find(h);if(it!=counts.end()&&++it->second.second<=it->second.first)b.n[k+1]++;
   }}return b;
 }
};
struct SentList {
 vector<Fea> candidates;
 vector<Stats> stats;
 unordered_set<U,Hasher> hs;
};
vector<SentList> batches;
vector<V> devref;
double refsize=0;
int A=0,N=0;
void readfiles(int first,int size,int count,char**files){
 readtrain();readin(model.text,"/data/dev");
 for(int i=4;i<src.size();i++){
   string w=src.names[i];
   if(w.size()&&isdigit((unsigned char)w[0]))for(char&c:w)if(c=='.')c=',';else if(c==',')c='.';
   tgt.add(w);
 }
 tgt.read(devref,"/data/dev/reference.en",0);batches.resize(size);
 vector<Ref> rs(size);for(int i=0;i<size;i++){rs[i].init(devref[i+first]);refsize+=devref[i+first].size();}
 long long full=0,dups=0;
 for(int j=0;j<count;j++){
   FILE*f=fopen(files[j],"rb");if(!f){perror(files[j]);abort();}
   for(int t=0;t<size;t+=500){
    int T=min(size-t,500);
    struct Read{Fea fe;V y;};vector<vector<Read>> buf(T);
    for(auto&v:buf){int l;load(f,l);full+=l;v.resize(l);for(auto&w:v){load(f,w.fe);load(f,w.y);}}
    #pragma omp parallel for schedule(dynamic,20) reduction(+:dups)
    for(int i=t;i<t+T;i++){
      auto&d=batches[i];for(auto&w:buf[i-t]){
        U h=0;for(float z:w.fe.x)h=append(h,int(roundf(z*900)));if(!d.hs.insert(h).second){dups++;continue;}
        d.candidates.push_back(w.fe);d.stats.push_back(rs[i].calc(w.y));
      }
    }
   }
   fclose(f);
 }
 for(auto&d:batches){d.hs.clear();d.hs.rehash(0);d.candidates.shrink_to_fit();}
 cerr<<" read "<<full-dups<<" distinct of "<<full<<endl;
}
Fea prior=W;
Fea lower={{1,0,.05,.05,0,0,0,-3,.01,.0,.0,-6,-2,-.55,0,-1.5,-.25,-.1,-.1,-.3,-.3,-.2,-.2,-.6,-.35,-2,-4}};
Fea upper={{1,.8,1.4,1.5,1.4,1.25,8,4,1.3,1.5,1.5,3,2,.74,3.5,1.5,1.5,2.8,2.2,1.4,1.65,.9,.9,2.4,1.8,2.8,2}};
Fea dev={{0,.17,.36,.35,.29,.28,1.45,1.1,.26,.42,.42,1.8,.68,.24,.62,.49,.40,.63,.48,.38,.42,.22,.22,.72,.46,.86,1.12}};
double reg=.013;
struct Event {float x;Stats diff;bool operator<(const Event&b)const{return x<b.x;}};
struct Line {
 vector<Event> ev;
 Stats cur;
 void add(const SentList& d,const Fea&w,const Fea&dir,float a,float b){
   int n=d.candidates.size();float vals[n],s[n];int j=0,k=0;float left=-1e30,right=-1e30;
   for(int i=0;i<n;i++){
     auto &f=d.candidates[i];float p=vals[i]=f.dot(w),q=s[i]=f.dot(dir);
     float u=p+q*a,v=p+q*b;
     if(u>left){j=i;left=u;}if(v>right){k=i;right=v;}
   }
   cur+=d.stats[j];
   while(j!=k){
     int u=k;float x=b;float p=vals[j],q=s[j];
     for(int i=0;i<n;i++)if(s[i]>q&&p-vals[i]<(s[i]-q)*x){u=i;x=(p-vals[i])/(s[i]-q);}
     ev.push_back({x,d.stats[u]-d.stats[j]});j=u;if(x>=b)break;
   }
 }
 double optimize(Fea&w,const Fea&dir){
   double l=-4.,r=4.,px=0,py=0,pz=0;
   for(int i=1;i<NF;i++){
     double x=w.x[i],y=dir.x[i];if(abs(y)>1e-8){double a=(lower.x[i]-x)/y,b=(upper.x[i]-x)/y;l=max(l,min(a,b));r=min(r,max(a,b));}
     if(dev.x[i]<=0)continue;
     double z=1./dev.x[i];x=(x-prior.x[i])*z;y*=z;
     px+=y*y;py+=x*y*2;pz+=x*x;
   }
   auto cost=[&](double v){return reg*((px*v+py)*v+pz);};
   l=min(l,0.);r=max(r,0.);
   for(auto&d:batches)add(d,w,dir,l,r);
   sort(ev.begin(),ev.end());
   double best=-1e30,u=0;double a=l;
   for(int i=0;i<=ev.size();i++){
     double b=i==ev.size()?r:ev[i].x;
     if(b>a){double x=(a+b)*.5;if(b-a>.08)x=clamp(-(py*.5)/(px+1e-10),a+.035,b-.035);
       double z=cur.bleu(refsize)-cost(x);if(z>best)u=x,best=z;}
     a=b;if(i<ev.size())cur+=ev[i].diff;
   }
   for(int i=1;i<NF;i++)w.x[i]=clamp(w.x[i]+float(u)*dir.x[i],lower.x[i],upper.x[i]);
   return best;
 }
};
double eval(const Fea&w,bool verbose=true){
 Stats cur;for(auto&d:batches){int b=0;float z=-1e30;for(int i=0;i<d.candidates.size();i++){float x=d.candidates[i].dot(w);if(x>z)b=i,z=x;}cur+=d.stats[b];}
 double v=cur.bleu(refsize);if(verbose){cerr<<setprecision(5)<<"BLEU "<<v<<" len "<<cur.n[0]/refsize<<" weights ";w.show();}return v;
}
int main(int argc,char**argv){
 omp_set_num_threads(4);if(argc<7)return 1;
 int size=atoi(argv[1]),reps=atoi(argv[2]),cycles=atoi(argv[3]);setwts(argv[4]);
 readfiles(getenv("START")?atoi(getenv("START")):0,size,argc-6,argv+6);
 if(getenv("REG"))reg=atof(getenv("REG"));
 tick("mert");eval(W);vector<Fea> runs(max(1,reps),W);vector<double> vals(runs.size());
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<reps;i++){
   mt19937 rg(8563+743*i+31*argc);
   normal_distribution<float> randn;
   Fea w=i%4==3?prior:W;auto perturb=[&](){Fea d;for(int j=1;j<NF;j++)d.x[j]=dev.x[j]*randn(rg);return d;};
   if(i&&i%4!=3)for(int j=1;j<NF;j++)w.x[j]=clamp(w.x[j]+dev.x[j]*.34f*randn(rg),lower.x[j]+.02f,upper.x[j]-.02f);
   V order(NF-1);iota(order.begin(),order.end(),1);
   double old=0;
   for(int c=0;c<cycles;c++){
     shuffle(order.begin(),order.end(),rg);
     Fea prev=w;double score=0;
     auto axis=[&](int j){if(dev.x[j]){Fea d;d.x[j]=dev.x[j];score=Line().optimize(w,d);}};
     axis(WP);if(c<2)axis(Rare);
     for(int j:order)axis(j);
     axis(WP);
     for(int j=0;j<6;j++)score=Line().optimize(w,perturb());
     if(score<old+.001)break;old=score;
   }
   runs[i]=w;vals[i]=old;
 }
 double best=*max_element(vals.begin(),vals.end()),total=0;
 Fea avg;
 for(int i=0;i<runs.size();i++){double q=exp((vals[i]-best)/.062);total+=q;for(int j=0;j<NF;j++)avg.x[j]+=q*runs[i].x[j];}
 for(float&x:avg.x)x/=total;
 tick("result");if(reps)eval(runs[max_element(vals.begin(),vals.end())-vals.begin()]);eval(avg);
 if(reps){ofstream fo(argv[5]);avg.show(fo);}
}
