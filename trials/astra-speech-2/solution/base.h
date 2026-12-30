#pragma once
#include "pair.h"
using Files=vector<pair<string,string>>;
static Files getfiles(string dir,int n=-1,int off=0){
 vector<string> names;
 for(auto &ent:filesystem::directory_iterator(dir+"/input"))if(ent.path().extension()==".wav")names.push_back(ent.path().filename());
 sort(names.begin(),names.end());RNG r(31213);shuffle(names.begin(),names.end(),r);
 Files files;for(int i=off;i<(int)names.size()&&(int)files.size()!=n;i++)files.emplace_back(dir,names[i]);return files;
}
static RF rfPitch;
static void loadPitch(){rfPitch.load(env("PITCH","pitch.rf"));}
static Files trainset(int n,int off=0){return getfiles("/data/train",n,off);}
struct Stats{
 vector<double> items;void add(double x){items.push_back(x);}
 void show(string s){double n=items.size();if(n<=0)return;
  double a=accumulate(items.begin(),items.end(),0.)/n, b=0;for(auto x:items)b+=(x-a)*(x-a);
  sort(items.begin(),items.end());fprintf(stderr,"%-16s avg %8.4f std %7.4f n=%d ",s.c_str(),a,sqrt(b/n),(int)n);
  for(float p:{.01,.1,.25,.5,.75,.9,.99})fprintf(stderr," %7.3f",items[int(n*p)]);
  fprintf(stderr,"\n");
 }
};
static double sisdr(const vector<float>&x,const vector<float>&y){
 double a=0,b=0,c=0,d=0,e=0,n=x.size();
 for(int j=0;j<int(n);j++){double u=x[j],v=y[j];a+=u;b+=v;c+=u*u;d+=v*v;e+=u*v;}
 c-=a*a/n;d-=b*b/n;e-=a*b/n;
 double h=e/(c+1.e-8),p=h*h*c;
 return 10*log10(p/(d+p-2*h*e+1.e-8)+1.e-8);
}
static double eval_sources(Mix&m,const vector<float>&y,const vector<float>&z){
 double a=sisdr(m.s1,y)+sisdr(m.s2,z),b=sisdr(m.s1,z)+sisdr(m.s2,y);
 return (max(a,b)-sisdr(m.s1,m.x)-sisdr(m.s2,m.x))*.5;
}
static void do_write(string name,const vector<float>&y,const vector<float>&z){
 ofstream f("/output/"+filesystem::path(name).stem().string()+".f32",ios::binary);
 f.write((char*)y.data(),y.size()*4).write((char*)z.data(),z.size()*4);
 if(!f)abort();
}
