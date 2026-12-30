#pragma once
#include "common.h"
enum Feature {
#define FEATURE(id,name,d,l,h,s) id,
#include "features.def"
#undef FEATURE
NF};
using Fea=array<float,NF>;
const char*names[NF]={
#define FEATURE(id,name,d,l,h,s) #name,
#include "features.def"
#undef FEATURE
};
const Fea starting={
#define FEATURE(id,name,d,l,h,s) float(d),
#include "features.def"
#undef FEATURE
};
Fea W=starting;
Fea lo,hi,scale,prior;
float dot(const Fea&a,const Fea&b){float z=0;for(int i=0;i<NF;i++)z+=a[i]*b[i];return z;}
void addto(Fea&a,const Fea&b,float sc=1){for(int i=0;i<NF;i++)a[i]+=b[i]*sc;}
void init_weights(){
#define FEATURE(id,name,d,l,h,s) lo[id]=l;hi[id]=h;scale[id]=s;
#include "features.def"
#undef FEATURE
 string fixed=","+cfg.S("fix")+",";
 for(int i=0;i<NF;i++){
  W[i]=cfg.F(names[i],W[i]);
  if(cfg.S("use").size()&&(","+cfg.S("use")+",").find(","+string(names[i])+",")==string::npos)scale[i]=0;
  if(fixed.find(","+string(names[i])+",")!=string::npos)scale[i]=0;
 }
 prior=cfg.I("center",1)?W:starting;
}
void print_weights(Fea w){fprintf(stderr,"Weights:");for(int i=0;i<NF;i++)if(w[i]!=0)fprintf(stderr," %s=%.4f",names[i],w[i]);fprintf(stderr,"\n");}
// Translation type, shared across all uses of a given source phrase.
struct Opt {
 VI y;vector<Link>a;
 Fea f={};
 float b[3]={},d[3]={}; // orientation relative to predecessor, successor
 unsigned short count=0;
 float pre=0,isolated=0,est=0;
};
