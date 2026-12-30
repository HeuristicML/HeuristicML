#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include <immintrin.h>
#include "vector.h"
#include <sys/mman.h>
using namespace std;
using u64=uint64_t; using u32=uint32_t; using u16=uint16_t; using u8=uint8_t;
using Bytes=vector<u8>;
void check(bool x){ if(!x)abort(); }
template<class T> T* zeros(size_t n){
 size_t bytes=n*sizeof(T); if(bytes>(1<<21))bytes=(bytes+2097151)&~size_t(2097151);
 void* p=mmap(0,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); check(p!=MAP_FAILED);
 if(bytes>=(1<<21))madvise(p,bytes,MADV_HUGEPAGE);
 return (T*)p;
}
inline u32 mix32(u32 v){v^=v>>16; v*=0x7feb352d; v^=v>>15; v*=0x846ca68b; return v^(v>>16);}
inline u64 mix64(u64 a){a^=a>>32;a*=0xd6e8feb86659fd93ULL;a^=a>>32;a*=0xd6e8feb86659fd93ULL;return a^(a>>32);}
inline u32 comb(u32 v){return v;}
template<typename... Args> inline u32 comb(u32 a,u32 b,Args... rest){return comb(a*8191+b,rest...);}
int ilog(u32 i){return 31-__builtin_clz(i|1);}
static const u32 SCALE=1<<24;
struct Coder {
 bool enc;
 FILE* f;
 u64 lo=0, hi=~u64(0), x=0;
 u64 size=0;
 u8 get(){return getc_unlocked(f);}
 void put(u64 a){putc_unlocked(a>>56,f);++size;}
 Coder(bool enc,FILE* f):enc(enc),f(f){if(!enc) for(int i=0;i<8;i++)x=(x<<8)+get();}
 inline int code(int b,int prob){
   u64 split=lo+(u64)((__uint128_t)(hi-lo)*u32(prob)>>24);
   if(!enc)b=x<=split;
   if(b)hi=split;else lo=split+1;
   while((lo^hi)<(u64(1)<<56)){
     if(enc)put(lo);else x=(x<<8)+get();
     lo<<=8; hi=(hi<<8)|255;
   }
   return b;
 }
 void finish(){if(enc)for(int i=0;i<8;i++)put(lo),lo<<=8;}
};

// Tokenize a few pieces of markup. Everything is byte-based, with quoting
// so this is well-defined even on broken or binary data.
const string token[]={"","&amp;","&quot;","&lt;","&gt;","[[","]]","''","{{","}}","\n","=="};
enum {AMP=1,QUOT,LT,GT,LNK,ENDLNK,ITAL,TMPL,ENDT,NL,EQ,ESC=12};
Bytes filterIn(const Bytes& s){
 Bytes d;d.reserve(s.size());
 for(int i=0;i<(int)s.size();){
   u8 c=s[i];if(c=='&'||c=='['||c==']'||c=='\''||c=='{'||c=='}'||c=='='){
     bool found=false;
     for(int j=(c=='&'?AMP:LNK);j<=EQ;j++){
       auto &t=token[j];if(c==t[0]&&i+t.size()<=s.size()&&!memcmp(s.data()+i,t.data(),t.size())){
         i+=t.size();d.push_back(j);found=true;break;
       }
     }
     if(found)continue;
   }
   if(c<=13 && c!=NL)d.push_back(ESC);
   if(c>=65&&c<=90&&i&&s[i-1]>=97&&s[i-1]<=122)d.push_back(13);
   d.push_back(c);++i;
 }
 return d;
}
Bytes filterOut(const Bytes& d){
 Bytes s;
 for(size_t i=0;i<d.size();i++){
   u8 c=d[i];
   if(c==13)continue;
   if(c==ESC){check(i+1<d.size());s.push_back(d[++i]);}
   else if(c>=1&&c<=EQ){auto &t=token[c];s.insert(s.end(),t.begin(),t.end());}
   else s.push_back(c);
 }
 return s;
}
bool lower(int c){return c>='a'&&c<='z';}
bool upper(int c){return c>='A'&&c<='Z';}
bool num(int c){return c>='0'&&c<='9';}
bool letter(int c){return lower(c|32);}
int lc(int c){return upper(c)?c+32:c;}
bool vowel(int c){c|=32;return c=='a'||c=='e'||c=='i'||c=='o'||c=='u';}
bool isword(int c){return letter(c)||c>=128;}

// Variable length tree common to all the predictive distributions. The two
// alphabetic subtrees correspond node by node, so models can pool cases.
struct CodeTree {
 struct Path {int n;u8 node[32], y[32];} path[256];
 int next[256][2];
 u8 branch[2][256][256], alias[2][256]; // branch: 0 off path, 1 zero, 2 one
 int cnt=0;
 int build(vector<int> chars,bool alpha=false){
   if(chars.size()==1)return 256+chars[0];
   int p=cnt++;
   int n=chars.size(), k=n/2;
   if(alpha){if(n==26)k=6;if(n==20)k=4;if(n==16)k=5;if(n==11)k=4;if(n==7)k=2;if(n==5)k=2;}
   else if(n>128)k=n-128;
   next[p][1]=build({chars.begin(),chars.begin()+k},alpha);
   next[p][0]=build({chars.begin()+k,chars.end()},alpha);
   return p;
 }
 void visit(int p,Path a){
   if(p>=256){path[p-256]=a;return;}
   int i=a.n++;a.node[i]=p;
   for(int bit=0;bit<2;++bit){a.y[i]=bit;visit(next[p][bit],a);}
 }
 CodeTree(){
   cnt=2;next[0][1]=1;
   string l="eiyaoutnsrldchmfpgbvwkxjqz";
   vector<int> v(l.begin(),l.end());
   next[1][0]=build(v,true);for(int& c:v)c-=32;next[1][1]=build(v,true);
   check(cnt==52);next[0][0]=cnt++;next[52][1]=256+' ';
   next[52][0]=cnt++;next[53][1]=build({'1','2','0','9','8','3','4','5','6','7'});
   next[53][0]=cnt++;int k=next[53][0];
   v={'.',',','-',':',NL,LNK,ENDLNK,'|'};next[k][1]=build(v);
   vector<int> more={ITAL,QUOT,TMPL,ENDT,'(',')','/', '\'','*','=','[',']',LT,GT,'>','<'};
   v.insert(v.end(),more.begin(),more.end());
   next[k][0]=cnt++;int r=next[k][0];next[r][1]=build(more);
   vector<int> rest;for(int i=0;i<256;i++)if(!letter(i)&&!num(i)&&i!=' '&&find(v.begin(),v.end(),i)==v.end())rest.push_back(i);
   next[r][0]=build(rest);check(cnt==255);
   visit(0,{});
   for(int i=0;i<256;i++)alias[1][i]=alias[0][i]=i>=27&&i<52?i-25:i,alias[0][i]=i;
   for(int f=0;f<2;f++)for(int c=0;c<256;c++){
     const Path& p=path[c];
     for(int i=0;i<p.n;i++)branch[f][alias[f][p.node[i]]][c]=1+p.y[i];
   }
 }
} tree;
