#pragma once
#include "common.h"
// Group inflectional neighbours by learning orthographic edits typical
// of the vocabulary. Used only for a soft prior within alignment.
namespace Family {
struct Rule {int supp=0;float val=0;};
void learn(const Dict&d,V&gp){
  int n=d.size();V rank(n);gp.resize(n);iota(gp.begin(),gp.end(),0);iota(rank.begin(),rank.end(),0);
  sort(rank.begin()+4,rank.end(),[&](int i,int j){return d.freq[i]>d.freq[j];});
  unordered_map<string,V> head;
  unordered_map<string,Rule> rules;
  for(int k=4;k<n;k++){
    int i=rank[k];auto&s=d.names[i];
    for(int l=max<int>(int(s.size())-4,3);l<=int(s.size())&&l*2>=s.size();l++)head[s.substr(0,l)].push_back(i);
  }
  for(auto&z:head){auto&v=z.second;int len=z.first.size();
    for(int i=0;i<v.size();i++)for(int j=i+1;j<v.size();j++){
       auto&a=d.names[v[i]],&b=d.names[v[j]];if(a[len]==b[len])continue;
       rules[b.substr(len)+'|'+a.substr(len)].supp++;
    }
  }
  for(auto&z:rules)z.second.val=logf(z.second.supp+.01f);
  for(int k=4;k<n;k++){
    int i=rank[k];auto&s=d.names[i];if(s.size()<4||d.freq[i]>800)continue;
    int end=i;float high=-1;
    for(int l=max<int>(int(s.size())-4,3);l<=int(s.size())&&l*2>=s.size();l++){
       for(int j:head[s.substr(0,l)]){
          if(j==i)break;auto&t=d.names[j];if(s[l]==t[l])continue;
          auto&r=rules[s.substr(l)+'|'+t.substr(l)];if(r.supp<24)continue;
          if(gp[j]!=j&&s.size()<6)continue;
          float p=.80f*r.val+.65f*logf(min(150,d.freq[j]))+.55f*l-.54f*(t.size()+s.size()-2*l);
          if(p>high)high=p,end=j;
       }
    }
    if(high>4.8f||s.size()>8&&high>4.2f)gp[i]=gp[end];
  }
  int num=0;for(int i=4;i<n;i++)num+=gp[i]!=i;cerr<<"morphological links "<<num<<" of "<<n<<endl;
}
void transitions(const Dict&d,V&v,string name){
 V c;FILE*f=fopen(name.c_str(),"rb");load(f,c);fclose(f);
 int id=153;
 for(int i=4;i<v.size();i++)if(d.freq[i]>=2100&&id<408)v[i]=id++;else if(d.freq[i]>=4)v[i]=c[i];else v[i]=151;
 cerr<<"transition classes "<<id<<endl;
}
}
