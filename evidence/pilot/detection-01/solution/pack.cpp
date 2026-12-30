#include "base.h"
// variable resolution 4-bit quantizer for caching region descriptors
static constexpr byteu val[16]={128,133,139,145,152,161,175,201,128,123,117,111,104,95,81,55};
extern "C" void pack4(const byteu*x,byteu*y,int d,int n){
 byteu lut[256];for(int i=0;i<256;i++){
  int j=0;for(int k=1;k<16;k++)if(abs(val[k]-i)<abs(val[j]-i))j=k;lut[i]=j;
 }
 long l=long(d)*n;
 for(long i=0;i<l;i+=128){
#ifdef __AVX512VBMI__
  auto l1=_mm512_loadu_si512(lut),l2=_mm512_loadu_si512(lut+64),l3=_mm512_loadu_si512(lut+128),l4=_mm512_loadu_si512(lut+192);
  auto cvt=[&](__m512i a){
   auto u=_mm512_permutex2var_epi8(l1,a,l2),v=_mm512_permutex2var_epi8(l3,a,l4);
   return _mm512_mask_blend_epi8(_mm512_movepi8_mask(a),u,v);
  };
  auto a=cvt(_mm512_loadu_si512(x+i)),b=cvt(_mm512_loadu_si512(x+i+64));
  _mm512_storeu_si512(y+i/2,_mm512_or_si512(a,_mm512_slli_epi16(b,4)));
#else
  for(int j=0;j<64;j++) y[i/2+j]=lut[x[i+j]]+(lut[x[i+64+j]]<<4);
#endif
 }
}
extern "C" void unpack4(const byteu*y,byteu*x,int d,int n){
 long l=long(d)*n;
#ifdef __AVX512BW__
 __m512i v=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)val)),mask=_mm512_set1_epi8(15);
 for(long i=0;i<l;i+=128){
  auto a=_mm512_loadu_si512(y+i/2);
  _mm512_storeu_si512(x+i,_mm512_shuffle_epi8(v,a&mask));
  _mm512_storeu_si512(x+i+64,_mm512_shuffle_epi8(v,(_mm512_srli_epi16(a,4)&mask)));
 }
#else
 for(long i=0;i<l;i+=128)for(int j=0;j<64;j++){
   byteu t=y[i/2+j];x[i+j]=val[t&15];x[i+j+64]=val[t>>4];
 }
#endif
}
extern "C" int selectboxes(int n,Box *b,float *hog,float*rank,int*out,int m){
 vector<float> weight(n,0.f);
 for(int c=0;c<20;c++){
  vector<int>ord(n);iota(ord.begin(),ord.end(),0);
  auto cmp=[&](int a,int b){return hog[a*20+c]>hog[b*20+c];};
  partial_sort(ord.begin(),ord.begin()+min(24,n),ord.end(),cmp);
  for(int j=0;j<min(n,24);j++)weight[ord[j]]=max(weight[ord[j]],float(3.3-log1pf(j)*1.0));
 }
 // keep a mix of high-quality segments and peaks of the category templates
 vector<pair<float,int>> order;
 for(int i=0;i<n;i++)order.emplace_back(-(weight[i]+.72f*rank[i]),i);
 sort(order.begin(),order.end());int k=0;
 vector<float>area(n);for(int i=0;i<n;i++)area[i]=b[i].a();
 for(auto [u,i]:order){
  bool ok=true;auto x=b[i];float t=k<m/3?.82f:.748f;
  for(int j=0;j<k;j++){
   if(x.inter(b[out[j]])>t/(1.f+t)*(area[i]+area[out[j]])){ok=false;break;}
  }
  if(ok){out[k++]=i;if(k>=m)break;}
 }
 return k;
}
