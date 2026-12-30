#pragma once
#include "base.h"
#include <unordered_map>
// A permutation of page bodies. Put the revision metadata in original
// order in its own part. The permutation itself is sent verbatim.
struct Reorder {
 static constexpr u8 delim=14;
 static vector<int> pages(const Bytes& s,int start=0){
   vector<int> v;
   for(int i=start;i+6<=s.size();i++)if(s[i]=='<'&&!memcmp(s.data()+i,"<page>",6))v.push_back(i);
   v.push_back(s.size());return v;
 }
 static int title(const Bytes& s,int a,int b){
   for(int i=a;i+8<=b;i++)if(s[i]=='<'&&!memcmp(s.data()+i,"</title>",8))return i+8;
   return b;
 }
 struct Page {
   int a,b,c,d;
   vector<pair<int,float>> terms;
   int size()const{return b-a+d-c;}
 };
 struct Term {vector<pair<int,float>> posting;int df=0;};
 vector<u16> order(const Bytes& s,vector<Page>& p){
    int n=p.size();vector<Term> terms;unordered_map<u32,int> dict;
    for(auto &page:p){
      vector<u32> v;
      auto scan=[&](int a,int b,int k){
        for(int j=a;j<b;){int i=j;u32 h=0;
          while(j<b&&isword(s[j]))h=h*1009+lc(s[j++]);
          if(j-i>=3)for(int u=0;u<k;u++)v.push_back(h);
          j++;
        }
      };
      scan(page.a,page.b,3);scan(page.c,page.d,1);
      sort(v.begin(),v.end());
      for(int i=0;i<(int)v.size();){
        int j=i+1;while(j<v.size()&&v[i]==v[j])++j;
        auto z=dict.emplace(v[i],terms.size());
        if(z.second)terms.emplace_back();
        int x=z.first->second;terms[x].df++;
        page.terms.emplace_back(x,1+logf(j-i));i=j;
      }
    }
    for(int i=0;i<n;i++){
      float ss=1;
      for(auto& [k,w]:p[i].terms){
        int df=terms[k].df;
        w*=logf((n+.5f)/(df+.5f));
        ss+=w*w*(df==1?.35f:1.f);
      }
      float r=1/sqrtf(ss);
      for(auto& [k,w]:p[i].terms){
        w*=r;
        if(terms[k].df>1&&terms[k].df<min(n/3+10,360))terms[k].posting.emplace_back(i,w);
      }
    }
    vector<float> score(n);vector<bool> used(n);vector<u16> perm;
    int at=0;
    for(int step=0;step<n;step++){
      used[at]=1;perm.push_back(at);
      for(auto [k,w]:p[at].terms)for(auto [j,v]:terms[k].posting)score[j]+=w*v;
      float best=-1;int next=at;
      for(int j=0;j<n;j++)if(!used[j]){
        float value=score[j];
        if((p[j].size()<220)==(p[at].size()<220))value+=.024f;
        if(j==at+1)value+=.01f;
        if(value>best){best=value;next=j;}
        score[j]*=.50f;
      }
      at=next;
    }
    return perm;
 }
 void encode(Bytes& s,FILE* f){
   auto v=pages(s);int n=v.size()-1;
   if(n<4||n>60000||find(s.begin(),s.end(),delim)!=s.end())n=0;
   u16 count=n;fwrite(&count,2,1,f);if(!n)return;
   Bytes out;out.reserve(s.size()+n);vector<Page> p;
   for(int i=0;i<n;i++){
     int a=v[i],d=v[i+1],b=title(s,a,d),c=b;
     for(int j=b;j+6<=d;j++)if(s[j]=='<'&&!memcmp(s.data()+j,"<text ",6)){c=j;break;}
     if(d-c<6)c=b;
     out.insert(out.end(),s.begin()+b,s.begin()+c);out.push_back(delim);
     p.push_back({a,b,c,d});
   }
   auto perm=order(s,p);
   fwrite(perm.data(),2,n,f);
   out.insert(out.end(),s.begin(),s.begin()+v[0]);
   for(int i:perm){auto& t=p[i];out.insert(out.end(),s.begin()+t.a,s.begin()+t.b);out.insert(out.end(),s.begin()+t.c,s.begin()+t.d);}
   s.swap(out);
 }
 vector<u16> perm;
 void read(FILE* f){u16 n;check(fread(&n,2,1,f)==1);perm.resize(n);if(n)check(fread(perm.data(),2,n,f)==n);}
 void decode(Bytes& s){
   int n=perm.size();if(!n)return;
   vector<int> m{0},r(n);
   for(int i=0,k=0;i<n;i++){
     while(s[k]!=delim)k++;m.push_back(++k);r[perm[i]]=i;
   }
   auto v=pages(s,m.back());check(v.size()==n+1);
   Bytes out;out.reserve(s.size());out.insert(out.end(),s.begin()+m.back(),s.begin()+v[0]);
   for(int i=0;i<n;i++){
     int a=v[r[i]],d=v[r[i]+1],b=title(s,a,d);
     out.insert(out.end(),s.begin()+a,s.begin()+b);
     out.insert(out.end(),s.begin()+m[i],s.begin()+m[i+1]-1);
     out.insert(out.end(),s.begin()+b,s.begin()+d);
   }
   s.swap(out);
 }
};
