// Dense local measurements and accumulation of soft histograms
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdio>
using namespace std;

namespace {
// linearly interpolated unsigned gradients in [0,2pi) bins
float lut[512*512][8];
struct Init {
    Init(){
        for(int y=-255;y<=255;y++) for(int x=-255;x<=255;x++){
            float a=atan2f(y,x)*(4/M_PI)+8;
            int b=int(a);
            float r=hypotf(x,y);
            float* p=lut[(y+255)*512+(x+255)];
            p[b%8]=r*(b+1-a);
            p[(b+1)%8]=r*(a-b);
        }
    }
} init;
}

// grayscale flat window SIFT with triangle interpolation between cells
// cells also define the sampling grid
extern "C" int dsift(const unsigned char* img,int h,int w,int c,float* out,float* pos,int mode){
    int ny=(h-2)/c-1, nx=(w-2)/c-1;
    if(ny<4||nx<4)return 0;
    vector<float> hist(ny*nx*8,0), row(w*8,0);
    const float norm=1.f/(c*c);
    for(int i=0;i<ny;++i){
        const int cy=(h-c*(ny-1))/2+i*c;
        fill(row.begin(),row.end(),0);
        for(int j=1-c;j<c;++j){
            const unsigned char* p=img+(cy+j)*w;
            float weight=norm*(c-abs(j));
            for(int x=1;x<w-1;++x){
                int dx=p[x+1]-p[x-1],dy=p[x+w]-p[x-w];
                const float* g=lut[(dy+255)*512+(dx+255)];
                for(int k=0;k<8;k++) row[8*x+k]+=weight*g[k];
            }
        }
        for(int x=0;x<nx;++x){
            float* dst=hist.data()+(i*nx+x)*8;
            int cx=(w-c*(nx-1))/2+x*c;
            for(int j=1-c;j<c;j++){
                float weight=c-abs(j);
                for(int k=0;k<8;k++)dst[k]+=weight*row[(cx+j)*8+k];
            }
        }
    }
    int n=0;
    for(int i=0;i<ny-3;++i) for(int x=0;x<nx-3;++x){
        float data[128];
        float sum=0;
        for(int j=0;j<4;++j){
            float* a=hist.data()+((i+j)*nx+x)*8;
            for(int k=0;k<32;k++){
                data[32*j+k]=a[k]; sum+=a[k]*a[k];
            }
        }
        float th=.2f*sqrtf(sum);
        if(th<2.0f && mode==0)continue;
        float l1=0;
        for(int j=0;j<128;j++){
            data[j]=min(data[j],th);
            l1+=data[j];
        }
        const float s=1.f/(l1+(mode?3.f:0.f));
        for(int j=0;j<128;j++)out[n*128+j]=sqrtf(s*data[j]);
        pos[n*3]=(w+c*(2*x-nx+4))*(.5f/w);
        pos[n*3+1]=(h+c*(2*i-ny+4))*(.5f/h);
        pos[n*3+2]=logf(max(.5f,th));
        ++n;
    }
    return n;
}

// Collect responsibility-weighted first and second raw moments for a Gaussian mixture.
extern "C" void accumulate(int n,int d,int k,const float* __restrict__ x2,const float* __restrict__ p, const int* __restrict__ groups, float* __restrict__ out){
    const int d2=d*2;
    const int stride=d2+1;
    for(int i=0;i<n;i++,p+=k,x2+=d2){
        float mx=p[0];
        for(int j=1;j<k;j++)mx=max(mx,p[j]);
        int jj[2048]; float pp[2048];
        float s=0;
        int cnt=0;
        for(int j=0;j<k;j++) if(p[j]>mx-9.f){
            float pr=expf(p[j]-mx);
            pp[cnt]=pr; jj[cnt]=j; cnt++; s+=pr;
        }
        float invs=1.f/s;
        float* base=out+groups[i]*(k*stride);
        for(int idx=0;idx<cnt;idx++){
            float* dest=base+jj[idx]*stride;
            float v=pp[idx]*invs;
            dest[d2]+=v;
            for(int l=0;l<d2;l++)dest[l]+=v*x2[l];
        }
    }
}

namespace {
// Uniform LBP codebook (at most two 0-to-1 or 1-to-0 transitions)
int uniform_code[256];
struct InitBinary {
    InitBinary(){
        int n=0;
        for(int x=0;x<256;x++){
            int edges=__builtin_popcount((x^((x>>1)|(x<<7)))&255);
            uniform_code[x]=edges<=2?n++:58;
        }
    }
} binary_codes;
}
extern "C" int binary_texture(const unsigned char* img,int h,int w,int c,float* out,float* pos,int mode){
    const int ny=(h-2)/c,nx=(w-2)/c;
    if(nx<4||ny<4)return 0;
    const int d=60;
    vector<float> cell(nx*ny*d);
    int offs[8]={-1-w,-w,1-w,1,1+w,w,-1+w,-1};
    for(int y=0;y<ny;y++) for(int x=0;x<nx;x++){
        auto o=cell.data()+(y*nx+x)*d;
        float energy=0;
        for(int i=0;i<c;i++)for(int j=0;j<c;j++){
            auto p=img+(1+y*c+i)*w+1+x*c+j;
            int a=0,b=0,mag=0;
            for(int k=0;k<8;k++){
                int v=p[offs[k]]-p[0];
                a+=(v>2)<<k;
                b+=(v< -2)<<k;
                mag+=abs(v);
            }
            o[uniform_code[a]]+=1;
            o[uniform_code[255-b]]+=1;
            energy+=mag;
        }
        o[d-1]=energy;
    }
    int n=0;
    const float sc=1.f/(32*c*c);
    for(int i=0;i<ny-3;++i) for(int x=0;x<nx-3;++x){
        float sum=0;
        for(int u=0;u<2;u++)for(int v=0;v<2;v++){
            const float* a=cell.data()+((i+2*u)*nx+x+2*v)*d;
            const float* b=a+nx*d;
            for(int j=0;j<d-1;j++)out[j]=sqrtf(sc*(a[j]+a[j+d]+b[j]+b[j+d]));
            float e=(a[d-1]+a[2*d-1]+b[d-1]+b[2*d-1])*sc;
            out[d-1]=.08f*log1pf(e);
            sum+=e;
            out+=d;
        }
        pos[3*n]=(x+2)*c*1.f/w;
        pos[3*n+1]=(i+2)*c*1.f/h;
        pos[3*n+2]=log1pf(sum)-3.25f;
        n++;
    }
    return n;
}

// Color and orientation co-occurrence descriptor. Direction histogram
// of the strongest gradient and the cell-wise Lab means & texture energy.
extern "C" int cgrad(const unsigned char* lab,int h,int w,int c,float* out,float* pos,int mode){
    const int ny=(h-2)/c-1,nx=(w-2)/c-1;
    if(nx<4||ny<4)return 0;
    const int d=12;
    vector<float> hist(ny*nx*d,0), row(w*d,0);
    const float norm=1.f/(c*c*c*c);
    for(int i=0;i<ny;++i){
        const int cy=(h-c*(ny-1))/2+i*c;
        fill(row.begin(),row.end(),0);
        for(int j=1-c;j<c;++j){
            const unsigned char* p=lab+(cy+j)*w*3;
            float weight=norm*(c-abs(j));
            for(int x=1;x<w-1;++x){
                const unsigned char* q=p+3*x;
                float* a=row.data()+d*x;
                int dx=q[3]-q[-3],dy=q[3*w]-q[-3*w];
                int mag=dx*dx+dy*dy;
                for(int b=1;b<3;b++){
                    int x1=q[3+b]-q[-3+b],y1=q[3*w+b]-q[-3*w+b];
                    int m=x1*x1+y1*y1;
                    if(8*m>mag){mag=8*m;dx=x1;dy=y1;}
                }
                const float* g=lut[(dy+255)*512+(dx+255)];
                float wt=weight*(mag>dx*dx+dy*dy?2.5f:1.f);
                for(int k=0;k<8;k++) a[k]+=wt*g[k];
                for(int b=0;b<3;b++)a[8+b]+=weight*q[b];
                a[11]+=weight*q[0]*q[0];
            }
        }
        for(int x=0;x<nx;++x){
            float* dest=hist.data()+(i*nx+x)*d;
            int cx=(w-c*(nx-1))/2+x*c;
            for(int j=1-c;j<c;j++){
                float weight=c-abs(j);
                for(int k=0;k<d;k++)dest[k]+=weight*row[(cx+j)*d+k];
            }
            dest[11]=sqrtf(max(0.f,dest[11]-dest[8]*dest[8]));
        }
    }
    int n=0;
    for(int i=0;i<ny-3;++i) for(int x=0;x<nx-3;++x){
        float data[128];
        float sum=0;
        for(int j=0;j<4;++j)for(int q=0;q<4;q++){
            const float* a=hist.data()+((i+j)*nx+x+q)*d;
            int id=j*4+q;
            for(int k=0;k<8;k++){
                data[id*8+k]=a[k]; sum+=a[k]*a[k];
            }
            out[128+id*4]=(a[8]-128)*.00095f;
            out[128+id*4+1]=(a[9]-128)*.0027f;
            out[128+id*4+2]=(a[10]-128)*.0027f;
            out[128+id*4+3]=(a[11]-12)*.0029f;
        }
        float th=.24f*sqrtf(sum);
        float l1=0;
        for(int j=0;j<128;j++){
            data[j]=min(data[j],th);
            l1+=data[j];
        }
        const float s=1.f/(l1+24);
        for(int j=0;j<128;j++)out[j]=sqrtf(s*data[j]);
        out+=192;
        pos[n*3]=(w+c*(2*x-nx+4))*(.5f/w);
        pos[n*3+1]=(h+c*(2*i-ny+4))*(.5f/h);
        pos[n*3+2]=log1pf(th)-3.45f;
        ++n;
    }
    return n;
}

// Oversampled large-window gradient histogram descriptor
extern "C" int stride_sift(const unsigned char* img,int h,int w,int step,float* out,float* pos,int flip){
    // 4x4 bins, distance between bin centers = 2*step
    const int ny=(h-2)/step-3,nx=(w-2)/step-3;
    if(ny<7||nx<7)return 0;
    const int c=step*2;
    vector<float> hist(ny*nx*8,0), row(w*8,0);
    const float norm=1.f/(c*c*c*c);
    for(int i=0;i<ny;++i){
        int cy=(h-step*(ny-1))/2+i*step;
        fill(row.begin(),row.end(),0);
        for(int j=1-c;j<c;++j){
            const unsigned char* p=img+(cy+j)*w;
            float weight=norm*(c-abs(j));
            for(int x=1;x<w-1;++x){
                int dx=p[x+1]-p[x-1],dy=p[x+w]-p[x-w];
                const float* g=lut[(dy+255)*512+(dx+255)];
                for(int k=0;k<8;k++)row[8*x+k]+=weight*g[k];
            }
        }
        for(int x=0;x<nx;++x){
            float* dst=hist.data()+(i*nx+x)*8;
            int cx=(w-step*(nx-1))/2+x*step;
            for(int j=1-c;j<c;j++){
                float weight=c-abs(j);
                for(int k=0;k<8;k++)dst[k]+=weight*row[(cx+j)*8+k];
            }
        }
    }
    int n=0;
    float coeff[4]={.79f,1,1,.79f};
    for(int i=0;i<ny-6;++i) for(int x=0;x<nx-6;++x){
        float data[128];
        float sum=0;
        for(int j=0;j<4;++j)for(int b=0;b<4;b++){
            const float* a=hist.data()+((i+2*j)*nx+x+2*b)*8;
            float r=coeff[j]*coeff[b];
            for(int k=0;k<8;k++){
                float f=r*a[k];data[32*j+8*b+k]=f; sum+=f*f;
            }
        }
        float th=.2f*sqrtf(sum);
        if(th<1.4f)continue;
        float l1=0;
        for(int j=0;j<128;j++){
            data[j]=min(data[j],th);
            l1+=data[j];
        }
        const float s=1.f/l1;
        for(int j=0;j<128;j++)out[n*128+j]=sqrtf(s*data[j]);
        pos[n*3]=(w+step*(2*x-nx+7))*(.5f/w);
        pos[n*3+1]=(h+step*(2*i-ny+7))*(.5f/h);
        pos[n*3+2]=logf(th)-2.8f;
        ++n;
        if(flip){
            for(int j=0;j<4;++j)for(int b=0;b<4;b++) for(int k=0;k<8;k++)
                out[n*128+j*32+b*8+k]=out[n*128-128+j*32+(3-b)*8+(12-k)%8];
            pos[n*3]=1-pos[n*3-3];pos[n*3+1]=pos[n*3-2];pos[n*3+2]=pos[n*3-1];n++;
        }
    }
    return n;
}

// Pairwise layout of appearances inside 4 x 4 cells. Comparisons across a
// window are invariant to color identity and to offset in luminance.
extern "C" int relations(const unsigned char* img,int h,int w,int c,float* out,float* pos,int mode){
    const int ny=(h-2)/c,nx=(w-2)/c,d=16;
    if(ny<4||nx<4)return 0;
    vector<float> filt(ny*nx*d,0);
    for(int y=0;y<ny;y++)for(int x=0;x<nx;x++){
        float* o=filt.data()+(y*nx+x)*d;
        for(int i=0;i<c;i++)for(int j=0;j<c;j++){
            auto p=img+3*((1+y*c+i)*w+1+x*c+j);
            int dx=p[3]-p[-3],dy=p[3*w]-p[-3*w];
            auto g=lut[(dy+255)*512+dx+255];
            for(int k=0;k<8;k++)o[k]+=g[k];
            for(int k=0;k<3;k++)o[8+k]+=p[k];
            for(int k=0;k<3;k++)o[12+k]+=p[k]*p[k];
        }
        float mag=0;
        for(int k=0;k<8;k++)mag+=o[k];
        for(int k=0;k<8;k++)o[k]=sqrtf(o[k]/(mag+c*c*4));
        float r=1.f/(c*c);
        for(int k=0;k<3;k++){
            o[8+k]*=r;
            o[12+k]=sqrtf(max(0.f,r*o[12+k]-o[8+k]*o[8+k]));
        }
        o[8]*=.51f;o[12]*=.51f;
        o[11]=.38f*logf(1+mag*r);
        o[15]=.33f*logf(1+o[12]+o[13]+o[14]);
    }
    int n=0;
    for(int i=0;i<ny-3;++i) for(int x=0;x<nx-3;++x){
        const float* a[16];float energy=0;
        for(int k=0;k<16;k++){
            a[k]=filt.data()+((i+k/4)*nx+x+k%4)*d;
            energy+=a[k][11];
        }
        
        for(int l=0;l<16;l++)for(int k=l+1;k<16;k++){
            const float *p=a[k],*q=a[l];
            float dc=0,dt=0;
            for(int j=0;j<8;j++)dt+=(p[j]-q[j])*(p[j]-q[j]);
            for(int j=8;j<11;j++){
                float b=p[j]-q[j],e=p[j+4]-q[j+4];dc+=b*b+.8f*e*e;
            }
            dt+=(p[11]-q[11])*(p[11]-q[11])+(p[15]-q[15])*(p[15]-q[15]);
            float z=1.f/(1.f+.0024f*dc);
            float t=1.f/(1.f+1.9f*dt);
            *out++=z;*out++=1.4f*t;

        }
        pos[3*n]=(x+2.f)*c/w;
        pos[3*n+1]=(i+2.f)*c/h;
        pos[3*n+2]=.2f*energy-3.3f;
        ++n;
    }
    return n;
}
