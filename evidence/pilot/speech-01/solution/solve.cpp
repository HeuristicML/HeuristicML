// Single-channel two-speaker estimator. Each invocation fits one full
// set of acoustic, grouping and complex separation models from scratch.
#include "fine.h"
struct File {
 string dir,id;bool label=true;
 void read(Wave&w){w.load(dir,id,label);}
};
vector<File> files(string root,int start,int n,bool label=true){
 vector<File> list;
 for(auto &p:filesystem::directory_iterator(root+"/input"))if(p.path().extension()==".wav")list.push_back({root,p.path().stem(),label});
 sort(list.begin(),list.end(),[](File a,File b){return a.id<b.id;});
 if(root=="/data/train" && (WIN==328))reverse(list.begin(),list.end());
 if(n>=0&&start+n<list.size())list.resize(start+n);
 if(start>0)list.erase(list.begin(),list.begin()+min((int)list.size(),start));

 return list;
}
template<class Func> void parallel(vector<File> &list,Func fun,Data *data=nullptr,Stats *stats=nullptr){
 #pragma omp parallel for ordered schedule(dynamic)
 for(int i=0;i<list.size();i++){
  Wave w;list[i].read(w);Data d;Stats st;Rng r(i+15001);
  fun(w,d,st,r,i);
  #pragma omp ordered
  {
   if(data)data->append(d);
   if(stats)stats->merge(st);
  }
 }
}
constexpr int nt=18;
Forest pm1,pm2;
void fitpitch(){
 for(int other=0;other<2;other++){
  string name=other?"p2":"p1";Forest &f=other?pm2:pm1;
 
 
  int n=165;auto list=files("/data/train",0,n);Data d;
  parallel(list,[&](Wave &w,Data &d,Stats &st,Rng&r,int i){
   Track a;a.init(w);if(other)a.choose(pm1,false);
   a.choose(f,other,&d,&r,max(2,n*9/950));
  },&d);
  timeit("extract "+name);
  f.fit(d,{nt,160000,12,17,25});timeit("fit "+name);
 }
}
Forest maskmod;
void fitmask(){

 int n=165;auto list=files("/data/train",180,n);Data d;
 int stride=max(2,n*10/850);
 parallel(list,[&](Wave &w,Data &d,Stats &st,Rng&r,int i){
  Track a;a.init(w);a.choose(pm1,false);a.choose(pm2,true);Local b;b.init(w,a);Masker m(a,b);m.process(maskmod,&d,&r,stride);
 },&d);
 timeit("extract mask");maskmod.fit(d,{nt,200000,16,19,25});timeit("fit mask");
}
void local(const Wave&w,Local&b){
 Track a;a.init(w,false);a.choose(pm1,false);a.choose(pm2,true);b.init(w,a);Masker m(a,b);m.process(maskmod);
 if(w.ref())b.labels(a);
}
Proj emb,pha;
void fitembed(){

 int n=800;auto list=files("/data/train",0,n);Scatter a,b;
 parallel(list,[&](Wave &w,Data &d,Stats &st,Rng&r,int i){
  Local l;local(w,l);Views v;v.init(l);Scatter q,p;embedtrain(w,l,v,q,p);
  #pragma omp critical
  {a.merge(q);b.merge(p);}
 });
 emb.fit(a,.04f);pha.fit(b,.055f);timeit("discriminant analysis");
}
Forest pair1;
constexpr int stride=12;
void fitpair(){

 int n=440;auto list=files("/data/train",800,n);Data d;
 int cnt=min(3500,1500000/n);
 parallel(list,[&](Wave &w,Data &d,Stats &st,Rng&r,int i){
  Local b;local(w,b);Views g;g.init(b);Person u;u.init(w,b,g,emb,pha);pairtrain(b,g,u,d,r,cnt);
 },&d);
 timeit("pairs");pair1.fit(d,{24,300000,23,20,32});timeit("fitpair");
}

Forest resol;
void fitresolve(){

 int n=310;auto list=files("/data/train",1240,n);Data d;
 parallel(list,[&](Wave &w,Data &d,Stats &st,Rng&r,int i){
  Local b;local(w,b);Views g;g.init(b);Person u;u.init(w,b,g,emb,pha);Graph h;h.init(g,stride);h.fill(g,u,pair1);float lam;vf p=h.solve(lam);
  Resolve rs(g,u,h,p,lam);rs.samples(b,d);
 },&d);
 timeit("resolve");resol.fit(d,{40,260000,27,18,52});timeit("fit resolve");
}
Forest lastmask;
void fitfinal(){

 int n=260;auto list=files("/data/train",1550,n);Data d;
 int step=max(2,n*11/1000);
 parallel(list,[&](Wave &w,Data &d,Stats &st,Rng&r,int i){
  Local b;local(w,b);Views g;g.init(b);Person u;u.init(w,b,g,emb,pha);Graph h;h.init(g,stride);h.fill(g,u,pair1);float lam;vf p=h.solve(lam);
  Resolve rs(g,u,h,p,lam);auto post=rs.apply(resol);Refine a(w,b,g,post,p,lam);a.samples(d,r,step);
 },&d);
 timeit("postmask");lastmask.fit(d,{28,360000,29,20,38});timeit("fit postmask");
}
Forest re,im,sl;
void fitfine(){

 int n=238;auto list=files("/data/train",1810,n);Data d;vf img,slope;
 int step=max(2,n*9/760);
 #pragma omp parallel for ordered schedule(dynamic)
 for(int i=0;i<list.size();i++){
  Wave w;list[i].read(w);Data data;vf I,S;Rng rng(i*5+470);
  Local b;local(w,b);Views g;g.init(b);Person u;u.init(w,b,g,emb,pha);Graph h;h.init(g,stride);h.fill(g,u,pair1);float lam;vf p=h.solve(lam);
  Resolve rs(g,u,h,p,lam);auto post=rs.apply(resol);Refine a(w,b,g,post,p,lam);Local out=b;a.apply(lastmask,out);
  Detail q(w,a,out);Fine z(q);z.samples(data,I,S,rng,step);
  #pragma omp ordered
  {d.append(data);img.insert(img.end(),I.begin(),I.end());slope.insert(slope.end(),S.begin(),S.end());}
 }
 timeit("detail");int trees=24;
 Data b=d;b.Y=move(img);im.fit(b,{trees,350000,36,18,40},31);timeit("fit im");
 b=d;b.Y=move(slope);sl.fit(b,{trees,350000,36,18,40},42);timeit("fit sl");
 re.fit(d,{trees,370000,38,20,34},53);timeit("fit re");
}
struct Estimate {
 vf diff;float lam,co;
 void save(string name){
  ofstream os(name,ios::binary);
  os.write((char*)&lam,4);os.write((char*)&co,4);os.write((char*)diff.data(),diff.size()*4);
  if(!os)throw runtime_error("write failed");
 }
};
Estimate separate(Wave&w){
 Local b;local(w,b);Views g;g.init(b);Person u;u.init(w,b,g,emb,pha);Graph h;h.init(g,stride);h.fill(g,u,pair1);float lam;vf p=h.solve(lam);
 Resolve rs(g,u,h,p,lam);auto post=rs.apply(resol);Refine a(w,b,g,post,p,lam);Local out=b;a.apply(lastmask,out);
 Detail q(w,a,out);Fine z(q);z.apply(re,im,sl);
 auto [y,t]=z.render(1,1.03f,1.15f,1.66f,1.65f);
 float sqs=0;for(int i=0;i<y.size();i++){y[i]-=t[i];sqs+=sq(y[i]);}
 return {move(y),lam,sqs/w.x.size()};
}
void applyModel(string root,int limit,string folder){
 auto list=files(root,0,limit,false);
 filesystem::create_directories(folder);
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<list.size();i++){
  Wave w;list[i].read(w);
  Estimate e=separate(w);
  e.save(folder+"/"+w.name+".tmp");
 }
 timeit("estimated "+to_string(list.size()));
}
int main(int argc,char **argv){
 ft.init();band_init();pitch_init();
 fitpitch();fitmask();fitembed();fitpair();fitresolve();fitfinal();fitfine();
 // Pass the unlabeled development inputs through the same estimator
 // for fitting the postfilter. Never use the test set to fit anything.
 string folder=argv[1];
 applyModel("/data/dev",240,folder+"-calib");
 applyModel(getenv("TEST_DIR"),-1,folder+"-eval");
}
