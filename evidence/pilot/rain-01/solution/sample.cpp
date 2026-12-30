#include <cstdint>
#include <algorithm>
using namespace std;
// gather a stack at a common set of points; spatial and optional scale interpolation
extern "C" void sample2(int n,int nf,const float* xy,const float** ptr,const float** ptrb,float frac,float* out,int pitch){
  const int s=384;
  const int B=1024;
  int ix[B];float dx[B],dy[B];
  for(int b=0;b<n;b+=B){
   int m=min(n-b,B);
   for(int i=0;i<m;i++){
    float x=max(0.f,min(s-1.f,xy[2*(b+i)])),y=max(0.f,min(s-1.f,xy[2*(b+i)+1]));
    int j=min(s-2,int(x)),k=min(s-2,int(y));ix[i]=j+s*k;dx[i]=x-j;dy[i]=y-k;
   }
   for(int f=0;f<nf;f++){
    auto o=out+f*pitch+b;
    if(!ptrb){
     for(int i=0;i<m;i++){
      auto p=ptr[f]+ix[i];float a=p[0]+dx[i]*(p[1]-p[0]),c=p[s]+dx[i]*(p[s+1]-p[s]);
      o[i]=a+dy[i]*(c-a);
     }
    }else{
     for(int i=0;i<m;i++){
      auto p=ptr[f]+ix[i],q=ptrb[f]+ix[i];
      float a=p[0]+dx[i]*(p[1]-p[0]),c=p[s]+dx[i]*(p[s+1]-p[s]);
      float d=q[0]+dx[i]*(q[1]-q[0]),e=q[s]+dx[i]*(q[s+1]-q[s]);
      o[i]=(1.f-frac)*(a+dy[i]*(c-a))+frac*(d+dy[i]*(e-d));
     }
    }
   }
  }
}
