#include "util.h"
// Unite candidate sets from two independently fitted translation pipelines. Learn probability of
// an n-gram from joint evidence, and clip repeated n-grams via occurrence index.
namespace Utility {
const int D2=D+23;
struct RichRow {
 B x[D2]={}; B label=0,order=0;
 float post=0;
};
struct Combined {
 vector<RichRow> rows;
 vector<ListItem> cands;
 int rlen=0,first=0;
};
vector<Combined> input;
vector<vector<float>> forecast;
vector<string> vocab;
const int usecols[20]={7,8,9,10,11,12,13,28,29,39,41,43,53,55,59,61,63,69,71,73};
void join(Combined&target,List&src,bool second,unordered_map<U,int,Hasher>& index){
   float best=-1e30f;for(auto&c:src.cands)best=max(best,c.model);
   V ids(src.rows.size(),-1);
   for(auto&c:src.cands){
     int j=0;c.model-=best;
     for(int i=0;i<c.t.size();i++){
       U key=0;
       for(int k=i;k<min<int>(c.t.size(),i+4);k++){
         key=append(key,c.t[k]);int old=c.grams[j];
         if(ids[old]<0){
            auto&z=src.rows[old];
            U sig=key^((z.x[1]-1)*0x9e3779b97987fe11ull);
            auto [it,b]=index.emplace(sig,index.size());int id=ids[old]=it->second;
            if(b){
              auto&x=target.rows.emplace_back();copy(z.x,z.x+D,x.x);x.label=z.label;x.order=z.order;x.post=.5f*z.post;
              x.x[D]=second?2:1;
            }else{
              auto&x=target.rows[id];assert(x.order==z.order&&x.label==z.label);
              x.post+=.5f*z.post;x.x[D]=3;
              for(int l=0;l<20;l++)x.x[D+1+l]=z.x[usecols[l]];
            }
         }
         c.grams[j++]=ids[old];
       }
     }
     target.cands.push_back(move(c));
   }
}
void readlists(string root){
 auto db=[&](string path){
   FILE*f=fopen((path+".util").c_str(),"rb");assert(f);int n;size_t sz;load(f,n);load(f,sz);vector<string> voc(sz);
   for(auto&w:voc){int l;load(f,l);w.resize(l);if(l&&!fread(w.data(),l,1,f))abort();}
   if(vocab.empty())vocab=move(voc);else assert(voc==vocab);
   input.resize(n);forecast.resize(n);return f;
 };
 FILE*a=db(root),*b=getenv("AUX")?db(getenv("AUX")):nullptr;
 for(int i=0;i<input.size();i++){
    auto&z=input[i];List l;l.read(a);z.rlen=l.rlen;z.first=l.cands.size();
    unordered_map<U,int,Hasher> keys;keys.reserve(l.rows.size()*2);z.rows.reserve(l.rows.size()*2);
    join(z,l,false,keys);if(b){List p;p.read(b);join(z,p,true,keys);}
    for(auto&x:z.rows){if(!b)x.post*=2;x.x[D+21]=B(roundf(250*x.post));x.x[D+22]=B((int(x.x[9])+int(x.x[D+3]))/2);}
 }
 fclose(a);if(b)fclose(b);tick("read combined utility data");
}
struct Split {
 int left=0;B feat=0,cut=0;float p;
};
struct Tree {
 vector<Split> nodes;
 float predict(const RichRow&row)const{
   int i=0;while(nodes[i].left){auto&n=nodes[i];i=n.left+(row.x[n.feat]>n.cut);}
   return nodes[i].p;
 }
};
struct Fit {
 Tree& t;mt19937 gen;
 int minleaf;
 Fit(Tree&t,int seed):t(t),gen(seed),minleaf(42+gen()%77){}
 void grow(RichRow*x,int n,int pos,int dep,int k){
    float prob=(pos+.25f)/(n+1.f);t.nodes[k].p=prob;
    if(n<minleaf*2||dep>=19||pos<9||pos+9>n)return;
    int feat=-1,best=0,nb=0,pb=0;
    float p=float(pos)/n,threshold=4.f*(p*(1-p)+.025f);
    B varied[D2]={};int nf=dep<=3?18:14;
    for(int f=0;f<nf;f++){
      int z=gen()%D2;if(varied[z]){f--;continue;}varied[z]=1;
      int a[256]={},b[256]={};
      for(int j=0;j<n;j++){B v=x[j].x[z];a[v]++;b[v]+=x[j].label;}
      int m=0,q=0;
      for(int j=0;j<255;j++)if(a[j]){
        m+=a[j];q+=b[j];if(m<minleaf||n-m<minleaf)continue;
        float u=q-m*p,score=(u*u*n)/(float(m)*(n-m));
        if(score>threshold)threshold=score,feat=z,best=j,nb=m,pb=q;
      }
    }
    if(feat<0)return;
    auto e=partition(x,x+n,[&](auto&r){return r.x[feat]<=best;});assert(e-x==nb);
    auto&v=t.nodes[k];v.feat=feat;v.cut=best;int id=v.left=t.nodes.size();t.nodes.resize(id+2);
    grow(x,nb,pb,dep+1,id);grow(x+nb,n-nb,pos-pb,dep+1,id+1);
 }
 void train(const vector<const RichRow*>&set,int n){
    vector<RichRow> samp(n);int hits=0;
    for(auto&row:samp){row=*set[gen()%set.size()];hits+=row.label;}
    t.nodes.reserve(n/22);t.nodes.resize(1);grow(samp.data(),n,hits,0,0);
 }
};
struct Forest {
 vector<Tree> trees;
 void fit(int l,int r,int nt,int n){
   vector<const RichRow*> examples;
   for(int i=0;i<input.size();i++)if(i<l||i>=r)for(auto&row:input[i].rows)examples.push_back(&row);
   tick("fitting "+to_string(nt)+" trees from "+to_string(examples.size())+" examples");trees.resize(nt);
   #pragma omp parallel for schedule(dynamic)
   for(int k=0;k<nt;k++){Fit one(trees[k],137+39*k);one.train(examples,n);}
   tick("trees learned");
 }
 void predict(int l,int r){
   #pragma omp parallel for schedule(dynamic)
   for(int i=l;i<r;i++){
      auto&v=input[i].rows;auto&pr=forecast[i];pr.assign(v.size(),0);
      for(auto&t:trees)for(int j=0;j<v.size();j++)pr[j]+=t.predict(v[j]);
      for(auto&x:pr)x/=trees.size();
   }
   tick("predicted");
 }
 void write(){FILE*f=fopen("mbr.bin","wb");dump(f,int(trees.size()));for(auto&t:trees)dump(f,t.nodes);fclose(f);}
 void read(){FILE*f=fopen("mbr.bin","rb");int n;load(f,n);trees.resize(n);for(auto&t:trees)load(f,t.nodes);fclose(f);}
};
struct Counts {
 int d[8]={};
 Counts& operator+=(const Counts&b){for(int i=0;i<8;i++)d[i]+=b.d[i];return *this;}
 Counts operator-(const Counts&b)const{Counts x;for(int i=0;i<8;i++)x.d[i]=d[i]-b.d[i];return x;}
 double bleu(double r)const{double h=1;for(int i=0;i<8;i+=2)h*=double(d[i+1])/max(d[i],1);return 100*sqrt(sqrt(h))*(d[0]<r?exp(1.-r/max(1,d[0])):1);}
};
const int N=10;
struct Wt {
 float w[N]={};
 float score(const Wt&b)const{float x=0;for(int j=0;j<N;j++)x+=w[j]*b.w[j];return x;}
 void show(ostream&out=cerr)const{for(float v:w)out<<setprecision(5)<<v<<' ';out<<endl;}
};
struct Candidate {Wt v;Counts s;};
vector<vector<Candidate>> pred;
void features(bool train){
 pred.resize(input.size());
 const float value[4]={.45f,.78f,1.22f,1.90f};
 #pragma omp parallel for
 for(int i=0;i<input.size();i++){
   auto&l=input[i];auto&v=pred[i];v.reserve(l.cands.size());
   for(auto&c:l.cands){
      auto&h=v.emplace_back();float*y=h.v.w;int n=c.t.size();
      y[0]=c.model-((&c-&l.cands[0]>=l.first)?.83f:0.f);y[1]=c.rev+4.6f*n;y[2]=c.rclass+4.96f*n;
      y[3]=-1.22f*n;y[4]=-2.22f*n;y[5]=n;y[6]=-.61f*n;y[7]=-.73f*n;
      y[8]=.46f*n;
      for(int j:c.grams){
        auto&r=l.rows[j];int k=r.order-1;float p=forecast[i][j];float w=value[k];
        y[3]+=p*w;y[4]+=r.post*w;
        if(k<2){y[6]+=p*w;y[7]+=r.post*w;}
        y[8]+=logf(.015f+p)*.12f;
        if(r.x[1]>1)y[9]-=k>0?.4f:.8f;
        if(train){h.s.d[2*k]++;h.s.d[2*k+1]+=r.label;}
      }
   }
 }
}
int pick(const vector<Candidate>&v,const Wt&w){float best=-1e30;int k=0;for(int i=0;i<v.size();i++){float s=v[i].v.score(w);if(s>best)best=s,k=i;}return k;}
void writeout(const Wt&w,string path){
 ofstream out(path);
 for(int i=0;i<pred.size();i++){
   int k=pick(pred[i],w);auto&t=input[i].cands[k].t;
   for(int j=0;j<t.size();j++){if(j)out<<' ';out<<vocab[t[j]];}out<<'\n';
 }
}
struct Metric {
 int l,r;double size=0;
 Metric(int l,int r):l(l),r(r){for(int i=l;i<r;i++)size+=input[i].rlen;}
 double eval(const Wt&w,bool verbose)const{
   Counts s;int ch=0;
   for(int i=l;i<r;i++){int k=pick(pred[i],w);ch+=k>0;s+=pred[i][k].s;}
   double b=s.bleu(size);
   if(verbose)cerr<<fixed<<setprecision(3)<<"BLEU "<<b<<" (ratio "<<s.d[0]/size<<" changed "<<ch<<") ";return b;
 }
 struct Event {float x;Counts diff;bool operator<(const Event&o)const{return x<o.x;}};
 double line(Wt&w,const Wt&dir,double xmin,double xmax)const{
    Counts cur;vector<Event> changes;
    for(int i=l;i<r;i++){
       auto&v=pred[i];int n=v.size();float p[n],q[n],u=-1e20,t=-1e20;int j=0,k=0;
       for(int z=0;z<n;z++){
         p[z]=w.score(v[z].v);q[z]=dir.score(v[z].v);
         float s=p[z]+q[z]*xmin,e=p[z]+q[z]*xmax;
         if(s>u)j=z,u=s;if(e>t)k=z,t=e;
       }
       cur+=v[j].s;
       while(j!=k){
         int m=k;float x=xmax;
         for(int z=0;z<n;z++)if(q[z]>q[j]&&p[j]-p[z]<x*(q[z]-q[j]))m=z,x=(p[j]-p[z])/(q[z]-q[j]);
         changes.push_back({x,v[m].s-v[j].s});j=m;if(x>=xmax)break;
       }
    }
    sort(changes.begin(),changes.end());
    double a=xmin,x=0,high=-1e20;
    for(int j=0;j<=changes.size();j++){
       double b=j==changes.size()?xmax:changes[j].x;
       if(b>a){double score=cur.bleu(size);if(score>high){high=score;x=(a+b)*.5;}}
       a=b;if(j<changes.size())cur+=changes[j].diff;
    }
    for(int k=0;k<N;k++)w.w[k]+=x*dir.w[k];return high;
 }
 void length(Wt&w)const{Wt d;d.w[5]=1;line(w,d,-7,7);}
 Wt optimize(Wt w,int seed,int level){
   mt19937 g(seed);normal_distribution<float>normal;
   float lo[N]={1,0,0,0,-.5,-7,-5,-2,-4,-.5},hi[N]={1,1.3,1.3,12,4,7,5,3,5,2};
   float steps[N]={0,.31,.29,2.2,.67,1,1.8,.78,1.5,.52};
   V axis{1,2,3,4,5};if(level)for(int k=6;k<N;k++)axis.push_back(k);
   length(w);
   for(int it=0;it<7;it++){
     shuffle(axis.begin(),axis.end(),g);axis.push_back(5);
     for(int j:axis){Wt d;d.w[j]=1;line(w,d,lo[j]-w.w[j],hi[j]-w.w[j]);}axis.pop_back();
     for(int rep=0;rep<7;rep++){
       Wt d;double a=-2,b=2;
       for(int j:axis){
          d.w[j]=steps[j]*normal(g);
          double l=(lo[j]-w.w[j])/d.w[j],r=(hi[j]-w.w[j])/d.w[j];
          a=max(a,min(l,r));b=min(b,max(l,r));
       }
       line(w,d,min(a,0.),max(b,0.));
     }
   }
   return w;
 }
};
void experiment(string path,int train){
 features(true);Metric fit(0,train),test(train,input.size()),all(0,input.size());
 auto show=[&](Wt w,bool len=true){if(len)fit.length(w);fit.eval(w,true);test.eval(w,true);all.eval(w,true);w.show();};
 show({{1}},false);show({{1}});show({{1,.38f,.2f}});show({{1,0,0,0,1}});show({{0,0,0,1}});show({{1,0,0,1}});show({{1,0,0,4}});show({{1,0,0,8}});
 Wt testmix={{1,.05f,.08f,8,0.f,6.11f}};show(testmix,false);
 tick("search");
 int reps=12;vector<Wt> opt(reps);
 #pragma omp parallel for
 for(int k=0;k<reps;k++)opt[k]=fit.optimize({{1,.26f,.22f,float(1+2*(k%5)),float(k%3)*.6f}},891+7*k,k%2);
 Wt avg;float total=0;double best=0;Wt b;
 for(auto v:opt){double z=fit.eval(v,false);if(z>best)best=z,b=v;}
 for(auto v:opt){float t=exp((fit.eval(v,false)-best)/.09);total+=t;for(int i=0;i<N;i++)avg.w[i]+=t*v.w[i];}
 for(auto&v:avg.w)v/=total;
 tick("optimized");show(b,false);show(avg,false);fit.length(avg);show(avg,false);
 ofstream os(path+".wts");avg.show(os);writeout(avg,path+".selected");
}
void run(int argc,char**argv){
 string mode=argv[1],name=argv[2];readlists(name);
 if(mode=="apply"){
   Forest f;f.read();f.predict(0,input.size());features(false);
   Wt w;ifstream in(argv[3]);for(auto&v:w.w)if(!(in>>v))abort();writeout(w,argv[4]);tick("risk decoded");return;
 }
 if(mode=="fit"){Forest f;f.fit(0,0,atoi(argv[3]),atoi(argv[4]));f.write();return;}
 if(mode=="cv"){
    int folds=atoi(argv[3]);
    for(int i=0;i<folds;i++){
      int l=input.size()*i/folds,r=input.size()*(i+1)/folds;
      Forest f;f.fit(l,r,atoi(argv[4]),atoi(argv[5]));f.predict(l,r);
    }
    FILE*f=fopen((name+".pred").c_str(),"wb");for(auto&v:forecast)dump(f,v);fclose(f);
    experiment(name,atoi(argv[6]));return;
 }
 FILE*f=fopen((name+".pred").c_str(),"rb");for(auto&v:forecast)load(f,v);fclose(f);
 experiment(name,atoi(argv[3]));
}
}
int main(int argc,char**argv){omp_set_num_threads(4);Utility::run(argc,argv);}
