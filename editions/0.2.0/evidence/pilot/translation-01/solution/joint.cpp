#include "joint.h"
namespace Joint {
void make(int cutoff){
 auto all=aligned();auto&idx=db.idx;db.keys.resize(4);db.stats.resize(4);idx.reserve(900000);
 vector<V> symbols(de.size());
 for(int k=0;k<all.size();k++){
  auto&u=all[k];V&t=symbols[k];
  for(int j=0;j<u.m;j++){
    int x=u.b[j]?u.b[j].lo:-1;
    U id=pairid(x<0?0:u.s[x],u.t[j]);
    auto [it,b]=idx.emplace(id,db.keys.size());
    if(b){db.keys.push_back(id);db.stats.push_back({});}
    int i=it->second;
    auto&z=db.stats[i];z.count++;
    if(x>=0){int a=2*(x*u.m+j);float p=u.data[a]/255.f,q=u.data[a+1]/255.f;z.reliability+=.15f*(p+q)+.70f*sqrtf(p*q);}
    t.push_back(i);
  }
 }
 // share a projected event for each long-tail word pair
 unordered_map<U,int,Hasher> words,tags;
 for(int i=0;i<db.stats.size();i++){
   auto&z=db.stats[i];U id=db.keys[i];int s=id>>32,t=id;
   U clazz=pairid(dc[s],ec[t]);
   if(i>=4){
    z.reliability=logf((z.reliability+.17f)/(z.count+.31f));
    z.word=words.emplace(z.count<cutoff?clazz|(1ull<<63):id,words.size()+4).first->second;
    z.tag=tags.emplace(clazz,tags.size()+4).first->second;
   }else z.word=z.tag=i;
 }
 FILE*f=fopen("joint.bin","wb");dump(f,db.keys);dump(f,db.stats);fclose(f);tick("symbolized");
 #pragma omp parallel for num_threads(2)
 for(int j=0;j<2;j++){
   V proj;for(auto&z:db.stats)proj.push_back(j?z.tag:z.word);
   LM model;model.train(symbols,5,&proj,false,1.03f);model.save(j?"jclm":"jlm");
 }
 tick("joint done");
}
}
int main(int argc,char**argv){omp_set_num_threads(4);readtrain();readclasses();Joint::make(argc>1?atoi(argv[1]):2);}
