#pragma once
#include "base.h"
// Distributional word classes. Recluster at expanding checkpoints, using
// only the already coded words. Each observation records left and right
// neighbors and boundary types. Moves are discrete exchanges, scored by
// the change in multinomial code length of an entire assignment.
struct Syntax {
 static constexpr int MAXW=1<<20, ALPHA=64, NCL=64, H=176, W=1200000;
 struct Word {u32 h; int freq; int row; int rank; u8 cls;};
 struct Obs {int id;u8 cap,left,right,shape;};
 struct Dist {int n=0,f[H]{};void inc(int i){f[i]++;n++;}};
 int *idx=zeros<int>(4*MAXW);
 Word *words=zeros<Word>(MAXW);
 Obs *seq=zeros<Obs>(W);
 int n=0,size=0,next=16384;
 u32 a=0,b=0,d=0,typ=0,freq=0;
 int get(u32 w){
   int& x=idx[mix32(w)%(MAXW*4)];
   if(x&&words[x].h==w)return x;
   if(size+1>=MAXW)return 0;
   x=++size;Word &z=words[x];z.h=w;z.cls=mix32(w+13)%NCL;z.rank=-1;return x;
 }
 int side(int c){
   if(c==' ')return 0;
   if(c==NL)return 1;
   if(c==LNK||c==ENDLNK)return 2;
   if(c=='-'||c=='\'')return 3;
   if(c=='.'||c==',')return 4;
   if(c==QUOT||c==ITAL)return 5;
   if(c=='|'||c==':')return 6;
   return 7;
 }
 void train(){
   int first=max(0,n-W);
   vector<int> v;
   for(int i=0;i<=size;i++)words[i].row=-1;
   for(int i=first;i<n;i++){
     int j=seq[i%W].id;
     if(words[j].freq>=6&&words[j].row==-1){v.push_back(j);words[j].row=-2;}
   }
   sort(v.begin(),v.end(),[&](int i,int j){return words[i].freq!=words[j].freq?words[i].freq>words[j].freq:i<j;});
   if(v.size()<ALPHA+NCL)return;
   if(v.size()>12500)v.resize(12500);
   int m=v.size();vector<Dist> f(m);
   for(int i=0;i<m;i++){Word& w=words[v[i]];w.row=i;w.rank=i;}
   auto neighbor=[&](const Obs& ob){
     int row=words[ob.id].row;
     return row>=0&&row<ALPHA?row:ALPHA+4*int(ob.cap)+min(3,int(ob.shape));
   };
   for(int i=first+1;i+1<n;i++){
     const Obs& z=seq[i%W];int j=words[z.id].row;if(j<ALPHA)continue;
     Dist& h=f[j];h.inc(neighbor(seq[(i-1)%W]));h.inc(72+neighbor(seq[(i+1)%W]));
     h.inc(144+z.left);h.inc(152+z.right);h.inc(160+z.cap);
   }
   Dist c[NCL];
   vector<int> active;
   for(int j=ALPHA;j<m;j++){
     if(f[j].n<25)continue;
     active.push_back(j);
     Dist& t=c[words[v[j]].cls];t.n+=f[j].n;for(int k=0;k<H;k++)t.f[k]+=f[j].f[k];
   }
   vector<double> value(2000005);
   for(int i=1;i<value.size();i++)value[i]=i*log(double(i));
   auto g=[&](int i){return i<(int)value.size()?value[i]:i*log(double(i));};
   int cols[H];
   for(int pass=0;pass<6;pass++){
     int changed=0;
     for(int j:active){
       int nc=0;Dist& z=f[j];auto& w=words[v[j]];int old=w.cls;
       c[old].n-=z.n;
       for(int k=0;k<H;k++)if(z.f[k]){cols[nc++]=k;c[old].f[k]-=z.f[k];}
       double best=-1e100;int winner=0;
       for(int k=0;k<NCL;k++){
         const Dist& t=c[k];double cost=g(t.n+H)-g(t.n+H+z.n);
         for(int h=0;h<nc;h++){
           int b=cols[h],u=t.f[b]+1;cost+=g(u+z.f[b])-g(u);
         }
         if(cost>best){best=cost;winner=k;}
       }
       changed+=winner!=old;w.cls=winner;
       c[winner].n+=z.n;for(int h=0;h<nc;h++){int k=cols[h];c[winner].f[k]+=z.f[k];}
     }
     if(!changed)break;
   }
 }
 void add(u32 hash,int length,int upperFlag,int left,int right){
   int j=get(hash);auto& w=words[j];w.freq++;
   seq[n%W]={j,u8(upperFlag!=0),u8(side(left)),u8(side(right)),u8(min(7,length/2))};
   n++;
   if(n>=next){train();next+=min(2000000,next);}
   d=b;b=a;freq=min(12,ilog(w.freq));
   a=w.rank>=0?w.rank<ALPHA?w.rank:ALPHA+w.cls:128+(upperFlag!=0)*9+min(8,length);
   typ=comb(freq,min(10,length),upperFlag);
 }
} syntax;
