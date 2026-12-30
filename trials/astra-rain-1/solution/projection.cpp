#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstdio>
using namespace std;
constexpr int B=16, D=12*B;
inline int group(const uint8_t*x){return (x[0]-1)*B+(x[1]>>4);}
extern "C" void ordered(const uint8_t*x,const uint8_t*y,int n,int f,const int*fs,int k,int*offset,float*data){
    const int yth[]={16,74,133,160,181,219};
    int cnt[D+1]={};
    for(int i=0;i<n;i++)cnt[group(x+size_t(i)*f)]++;
    int cur=0;
    for(int i=0;i<=D;i++){offset[i]=cur;cur+=cnt[i];cnt[i]=offset[i];}
    for(int i=0;i<n;i++){
        auto p=x+size_t(i)*f;
        int row=cnt[group(p)]++;
        float*u=data+size_t(row)*(k+8);
        for(int j=0;j<k;j++)u[j]=p[fs[j]];
        for(int j=0;j<6;j++)u[k+j]=y[i]>=yth[j];
        u[k+6]=y[i];u[k+7]=1;
    }
}
extern "C" void project(const uint8_t*x,int n,int f,const int*fs,int k,const float*W,float*z){
    for(int i=0;i<n;i++){
        auto p=x+size_t(i)*f;
        float pos=p[1]/16.f-.46875f;
        int l=max(0,min(14,int(pos)));
        float w=min(1.f,max(0.f,pos-l));
        const float *a=W+((p[0]-1)*B+l)*8*(k+1),*b=a+8*(k+1);
        float s[8]={},q[8]={};
        for(int j=0;j<k;j++){
            float r=p[fs[j]];
            for(int d=0;d<8;d++){
                s[d]+=r*a[8*j+d];q[d]+=r*b[8*j+d];
            }
        }
        for(int j=0;j<8;j++)z[i*8+j]=(1-w)*(a[8*k+j]+s[j])+w*(b[8*k+j]+q[j]);
    }
}
extern "C" void select_cols(const uint8_t*x,uint8_t*y,int n,int f,const int*sel,int k){
    for(int i=0;i<n;i++,x+=f,y+=k)for(int j=0;j<k;j++)y[j]=x[sel[j]];
}
