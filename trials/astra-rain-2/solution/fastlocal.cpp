#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cassert>

using namespace std;
// Local model terms, evaluated in-place for each query to limit memory traffic
extern "C" void fastlocal(const uint8_t* x,int n,int d,const int* fidx,int d1,
            const int* id,const float* slopes, const float* center,int k,int nq,float* res) {
    assert(d<768 && k<768);
    for(int i=0;i<n;i++) {
        const uint8_t* row=x+(size_t)i*d;
        float f[768],a[768];
        for(int l=0;l<d;l++) f[l]=(row[l]-127)*(1.f/60.f);
        f[0]=(f[0]+2.f)*14.f;
        int m=0;
        for(int l=0;l<d1;l++) a[m++]=f[fidx[l]];
        const int *p=id;
        const float q=(center[i]-127)/60.f;
        for(int j=0;j<13;j++)a[m++]=abs(f[*(p++)]-q);
        float h=f[*(p++)],mask=clamp(1.f-h*6.f,0.f,1.f);
        a[m++]=abs(h);a[m++]=mask;a[m++]=min(h,0.f);a[m++]=abs(f[*(p++)]);a[m++]=abs(q);
        a[m++]=max(f[*(p++)],0.f);a[m++]=max(f[*(p++)],0.f);
        for(int j=0;j<14;j++){a[m+j]=abs(f[p[j]]);a[m+14+j]=clamp(f[p[j]],-.5f,.5f);}
        m+=28;p+=14;
        for(int j=0;j<14;j++)a[m++]=f[*(p++)]*mask;
        float fact[]={f[p[0]]+.8f,f[p[1]]-.4f,f[p[2]],f[p[3]]+.85f,f[p[4]],f[p[5]]+.8f,mask};
        p+=6;
        float t[17];
        for(int l=0;l<17;l++)t[l]=f[*(p++)];
        for(float s:fact){
            for(int l=0;l<17;l++)a[m++]=s*t[l];
        }
        for(int l=0;l<18;l++){
            float u=f[*(p++)]; a[m++]=u*u;
        }
        a[m++]=1;
        assert(m==k);
        int ix=clamp((int)roundf(center[i]),0,nq-1);
        const float* co=slopes+(size_t)ix*k*8;
        float sum[8]={};
        for(int j=0;j<k;j++){
            for(int l=0;l<8;l++)sum[l]+=a[j]*co[8*j+l];
        }
        for(int l=0;l<7;l++)res[i*7+l]=clamp(sum[l],0.f,1.f);
    }
}
