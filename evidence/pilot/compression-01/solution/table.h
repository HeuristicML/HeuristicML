#pragma once
#include "base.h"
#include "lexical.h"
#ifndef TABLOG
#define TABLOG 26
#endif

// Quantized binary suffix counts. Orientation is the most recent outcome.
struct States {
 struct Info {int a,b;float prior;};
 Info info[128];
 u8 go[256][3];
 States(){
   int lim[]={31,19,16,14,12,10,9,8,8};
   int n=0,id[32][9]={};
   for(int b=0;b<=8;b++)for(int a=1;a<=lim[b];a++){
     id[a][b]=++n;
     float ap=(a+.35f)/(a+b+.7f);
     info[n]={a,b,ap};
   }
   check(n==127);
   for(int s=0;s<=255;s++){
     go[s][0]=s;
     for(int y=0;y<2;y++){
       int a=info[s>>1].a,b=info[s>>1].b;
       if((s&1)!=y){swap(a,b);if(b>5)b=min(8,5+(b-3)/4);}
       a=min(a+1,lim[b]);
       go[s][y+1]=2*id[a][b]+y;
     }
   }
 }
} states;

struct Entry {
 u32 tag;
 u8 n,hist[15];
 u32 idx() const {u32 x;memcpy(&x,hist,4);return x;}
 void setidx(u32 x){memcpy(hist,&x,4);}
 int score()const{return n;}
};
struct Bucket {
 Entry slot[3];
 u32 mask;
};
static_assert(sizeof(Bucket)==64);
const int DEEP=124;
struct Dense { u8 s[DEEP];u32 ex; };
struct Tail { u8 s[132]; };
// Stationary counts along the most important context chains.
struct Station {u8 c[64][2];};

struct Storage {
 static constexpr size_t nBuck=size_t(1)<<TABLOG;
 static constexpr u32 nFull=nBuck/2, nTail=nFull/12;
 Bucket* buckets=zeros<Bucket>(nBuck);
 Dense* full=zeros<Dense>(nFull);
 Tail* tail=zeros<Tail>(nTail);
 Station *st=zeros<Station>(nBuck/5);
 u32 ns=0;
 u32 nf=0,nt=0,freeList=0;
 void release(Entry *e){
   if(e->n>=16){u32 i=e->idx();Dense &d=full[i];memcpy(d.s,&freeList,4); freeList=i;}
 }
 u32 alloc(){
   if(freeList){u32 i=freeList; Dense& d=full[i];memcpy(&freeList,d.s,4);
     memset(d.s,0,128); if(d.ex)memset(tail+d.ex,0,132);return i;}
   if(nf+1<nFull)return ++nf;
   return 0;
 }
 Entry *get(Bucket* b,u32 tag){
   int j;
   if(b->slot[0].tag==tag)j=0;
   else if(b->slot[1].tag==tag)j=1;
   else if(b->slot[2].tag==tag)j=2;
   else {
     int l=b->mask&3;
     j=(l+1)%3;int k=(l+2)%3;
     if(b->slot[k].score()<b->slot[j].score() || (b->slot[k].score()==b->slot[j].score() && k!=int(b->mask>>2)))j=k;
     if(!b->slot[l].n)j=l;
     Entry* e=b->slot+j;
     release(e);e->n=0;e->tag=tag;
   }
   int l=b->mask&3;if(j!=l)b->mask=l*4+j;
   return &b->slot[j];
 }
} store;
struct Context {
 Bucket *bucket;
 Entry *e;
 Dense *d;
 u32 tag;
 int fold;bool stationary;Station *st;
 void prepare(u32 key,int model,int f){
   u64 h=mix64(key+(u64(model+1)<<32));
   bucket=store.buckets+(h&(store.nBuck-1));tag=(h>>32)|1;
   __builtin_prefetch(bucket,1);
   fold=f;stationary=model<8||(model>=11&&model<14)||model==15||(model>=18&&model<=21);
 }
 inline void lookup(){
   e=store.get(bucket,tag);d=nullptr;st=nullptr;
   if(e->n>=16){d=store.full+e->idx();__builtin_prefetch(d,1);
     if(stationary){u32 id;memcpy(&id,e->hist+4,4);if(id&&id<store.nBuck/5){st=store.st+id;__builtin_prefetch(st,1);}}}
 }
 inline void add(int c){
   const auto& p=tree.path[c];
   for(int k=0;k<p.n;k++){
     int node=tree.alias[fold][p.node[k]];
     u8 *s;
     if(node<DEEP)s=d->s+node;
     else{
       if(!d->ex){if(store.nt+1>=store.nTail)break;d->ex=++store.nt;}
       s=store.tail[d->ex].s+(node-DEEP);
     }
     *s=states.go[*s][1+p.y[k]];
     if(st&&node<64){
       auto c=st->c[node];int y=p.y[k];
       if(c[y]==255){c[y]=127;c[1-y]=(c[1-y]+1)>>1;}
       ++c[y];
     }
   }
 }
 void update(int c){
   if(e->tag!=tag)return;
   if(d){add(c);if(e->n<255)e->n++;return;}
   if(e->n<15){e->hist[e->n++]=c;return;}
   u32 idx=store.alloc();
   if(idx){
     d=store.full+idx;
     u32 si=0;
     if(stationary&&store.ns+1<store.nBuck/5){si=++store.ns;st=store.st+si;}
     for(int i=0;i<15;i++)add(e->hist[i]);
     add(c);e->setidx(idx);memcpy(e->hist+4,&si,4);++e->n;
   }else {memmove(e->hist,e->hist+1,14);e->hist[14]=c;}
 }
};
// Prepare views of the states at all bit positions of a symbol. Sparse
// entries are reconstructed from short byte histories.
struct Views {
 alignas(64) u8 one[2][256][256],tmp[64][256];
 u8 blank[256];
 u8 *view[3][64];
 Views(){
   for(int f=0;f<2;f++)for(int c=0;c<256;c++){
     auto& p=tree.path[c];
     for(int i=0;i<p.n;i++)one[f][c][tree.alias[f][p.node[i]]]=2+p.y[i];
   }
 }
 inline void setup(int i,const Context &a){
   if(a.d){
     view[0][i]=a.d->s;
     view[2][i]=a.d->s+(a.fold?2:27);
     view[1][i]=a.d->ex?store.tail[a.d->ex].s:blank;
     return;
   }
   const Entry& e=*a.e;
   u8 *p=blank;
   if(e.n==1)p=one[a.fold][e.hist[0]];
   if(e.n>=2){
     p=tmp[i];memset(p,0,256);
     for(int j=0;j<min(15,int(e.n));j++){
       auto &path=tree.path[e.hist[j]];
       for(int k=0;k<path.n;k++){
         int u=tree.alias[a.fold][path.node[k]];
         p[u]=states.go[p[u]][1+path.y[k]];
       }
     }
   }
   view[0][i]=p;view[1][i]=p+DEEP;view[2][i]=p+(a.fold?2:27);
 }
} views;

// Opposite orientations share counts. Each cell tabulates log odds of
// seeing the same outcome as the last one for this context.
struct Evidence {
 struct Cell {u16 n,k;float l;};
 alignas(64) Cell t[6][64][128];
 Cell *last[64];
 u8 dir[64];
 float sign[256],det[256];
 Evidence(){
   for(int s=2;s<256;s++){
     sign[s]=(s&1)?1:-1;
     det[s]=states.info[s>>1].b?0:sign[s]*1.5f;
   }
   for(auto& group:t)for(auto& r:group)for(int i=1;i<128;i++){
     float p=states.info[i].prior;r[i].l=flog(p)-flog(1-p);
   }
 }
 inline float predict(int i,int group,int s){
    Cell* a=t[group][i]+(s>>1);last[i]=a;dir[i]=s;
    return a->l*sign[s];
 }
 __attribute__((noinline)) void refresh(Cell& a,int id){
   if(a.n==32768){a.n/=2;a.k=(a.k+1)/2;}
   if(!id){a.n=a.k=0;return;}
   float p=states.info[id].prior;
   a.l=flog(a.k+24*p)-flog(a.n-a.k+24*(1-p));
 }
 inline void update(int y){
   for(int i=0;i<64;i++){
     Cell& a=*last[i];u8 s=dir[i];
     a.k+=(s&1)==y;
     if((++a.n&63)==0)refresh(a,s>>1);
   }
 }
} evidence;
int groupFor(int node){if(node<2)return node;if(node<52)return 2;if(node<54)return 3;if(node<63)return 4;return 5;}
