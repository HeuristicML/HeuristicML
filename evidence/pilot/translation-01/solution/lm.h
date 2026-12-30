#pragma once
#include "common.h"
// Modified interpolated Kneser-Ney. A state is the longest suffix that can be continued.
struct LM {
 struct State {float bow;int suf,start,len;};
 struct Arc {int w;int next;float lp;};
 vector<State> state;
 vector<Arc> arc;
 int voc;
 struct Build { int w=0,suf=0,c=0,children=0;float p=0,bow=0; };
 static unsigned hp(unsigned w){w*=0x9e3779b9;w^=w>>16;return w;}
 void train(const vector<V>&data,int order,const V*map=nullptr,bool rev=false,float ds=1.0f){
  int N=0,hi=3;
  for(const V&v:data){N+=v.size()+2;for(int w:v)hi=max(hi,map?(*map)[w]:w);}
  voc=hi+1;
  V pre;pre.reserve(N);
  for(const V&v:data){
    pre.push_back(BOS);
    for(int j=0;j<v.size();j++){int w=v[rev?v.size()-1-j:j];pre.push_back(map?(*map)[w]:w);}
    pre.push_back(EOS);
  }
  vector<Build> a;a.reserve(voc+int64_t(N)*(order-1));a.resize(voc);
  for(int i=0;i<voc;i++)a[i].w=i;
  V starts{0,1,voc},parent(voc);parent.reserve(a.capacity());V text=pre;
  {int k=1;while(k<N*1.5)k*=2;
   vector<U> keys(k);V index(k);
   int mask=k-1;
   for(int n=2;n<=order;n++){
    if(n>2)fill(keys.begin(),keys.end(),0);
    int x=0;
    for(int i=0;i<N;i++){
     int y=pre[i];pre[i]=0;
     if(x&&y&&a[y].w!=BOS){
       U key=pairid(x,a[y].w);int z=mix(key)&mask;
       while(keys[z]&&keys[z]!=key)z=(z+1)&mask;
       if(!keys[z]){
         keys[z]=key;index[z]=a.size();
         a.push_back({a[y].w,y});parent.push_back(x);a[x].children++;a[y].c++;
       }
       int id=pre[i]=index[z];
       if(n==order||text[i-n+1]==BOS)a[id].c++; 
     }
     x=y;
    }
    starts.push_back(a.size());
   }
  }
  // counts for n-grams containing BOS are raw counts; others distinct preceding types
  double sum=0;for(int i=1;i<voc;i++)sum+=a[i].c;
  for(int i=1;i<voc;i++)a[i].p=max(.3,a[i].c-.20+.20*sum/voc)/sum;
  a[UNK].p=.00000032f;
  V dest(a.size());state.clear();arc.clear();arc.resize(voc);state.push_back({});
  for(int n=1;n<=order;n++){
    int lo=starts[n],hi=starts[n+1];
    if(n>=2){
     double r[5]={};for(int i=lo;i<hi;i++)r[min(4,a[i].c)]+=(a[i].c<=4);
     double Y=r[1]/(r[1]+2*r[2]+.001);float d[4]={0};
     for(int m=1;m<=3;m++){d[m]=clamp(float((m-(m+1)*Y*r[m+1]/max(1.,r[m]))*ds),.14f,m-.012f);}
     // The arcs filled during construction of their parents hold indices into a[].
     for(int j=starts[n-1];j<lo;j++)if(a[j].children){
       auto &st=state[dest[j]];double den=0,b=0;int end=st.start+(st.len>0?st.len:1-st.len);
       for(int k=st.start;k<end;k++)if(int id=arc[k].next){int c=a[id].c;den+=c;b+=d[min(c,3)];}
       float scale=1./den,rest=b/den;st.bow=logf(rest);
       for(int k=st.start;k<end;k++)if(int id=arc[k].next){auto &v=a[id];v.p=(v.c-d[min(v.c,3)])*scale+rest*a[v.suf].p;}
     }
    }
    for(int i=lo;i<hi;i++){
     auto &q=a[i];int back=dest[q.suf];
     if(!q.children){dest[i]=back;continue;}
     int l=q.children,s=arc.size();if(l>9){int t=1;while(t<l*1.50)t*=2;l=1-t;arc.resize(s+t);}else arc.resize(s+l);
     dest[i]=state.size();state.push_back({0,back,s,l});
    }
    if(n==1){for(int i=1;i<voc;i++)arc[i]={i,dest[i],logf(a[i].p)};}else{
     for(int j=starts[n-1];j<lo;j++)if(a[j].children){auto&st=state[dest[j]];int end=st.start+(st.len>0?st.len:1-st.len);
       for(int k=st.start;k<end;k++)if(int id=arc[k].next){arc[k].next=dest[id];arc[k].lp=logf(a[id].p);}
     }
    }
    if(n<order){
     for(int id=hi;id<starts[n+2];id++){
       auto&st=state[dest[parent[id]]];int w=a[id].w;Arc* ar=&arc[st.start];
       if(st.len>0){while(ar->w)ar++;}
       else {unsigned mask=-st.len,j=hp(w)&mask;while(ar[j].w)j=(j+1)&mask;ar+=j;}
       ar->w=w;ar->next=id;
     }
    }
  }
  state.shrink_to_fit();arc.shrink_to_fit();
  cerr<<"LM order "<<order<<" vocab "<<voc<<" grams "<<a.size()<<" states "<<state.size()<<" arcs "<<arc.size()<<endl;
 }
 inline float advance(int& q,int w)const{
   float sum=0;
   while(q){
     const State& a=state[q];auto ar=arc.data()+a.start;
     if(a.len>0){
       for(int i=0;i<a.len;i++)if(ar[i].w==w){q=ar[i].next;return sum+ar[i].lp;}
     }else {
       unsigned mask=-a.len,i=hp(w)&mask;
       while(ar[i].w){if(ar[i].w==w){q=ar[i].next;return sum+ar[i].lp;}i=(i+1)&mask;}
     }
     sum+=a.bow;q=a.suf;
   }
   auto &r=arc[w<voc?w:UNK];q=r.next;return sum+r.lp;
 }
 int start()const{return arc[BOS].next;}
 void save(string name)const{FILE*f=fopen(name.c_str(),"wb");dump(f,voc);dump(f,state);dump(f,arc);fclose(f);}
 void read(string name){FILE*f=fopen(name.c_str(),"rb");load(f,voc);load(f,state);load(f,arc);fclose(f);}
};
struct Cache {
 struct Entry{U key;int next;float lp;};
 const LM* lm;
 vector<Entry> buf;
 int mask;
 void init(const LM& model,int bits=16){lm=&model;mask=(1<<bits)-1;buf.assign(mask+1,Entry{});}
 inline float step(int& q,int w){
   U k=pairid(q,w);Entry&r=buf[(uint32_t(q*0xb5297a4dU+w*0x68e31da4U)>>12)&mask];
   if(r.key!=k){r.key=k;r.lp=lm->advance(q,w);r.next=q;}else q=r.next;
   return r.lp;
 }
};
V dc,ec;F eadd;
void readclasses(){
 FILE*f=fopen("dec","rb");load(f,dc);fclose(f);f=fopen("enc","rb");load(f,ec);fclose(f);
 dc.resize(src.size(),UNK);ec.resize(tgt.size(),UNK);
 eadd.resize(tgt.size());V cnt(500);for(int i=4;i<tgt.size();i++)cnt[ec[i]]+=tgt.freq[i];
 for(int i=4;i<tgt.size();i++)eadd[i]=logf((tgt.freq[i]+.1f)/(cnt[ec[i]]+.1f));
}
