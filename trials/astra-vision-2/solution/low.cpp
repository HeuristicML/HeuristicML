#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdlib>
#include <cstdint>
using namespace std;

// Dense fixed-orientation SIFT; triangular interpolation in xy and angle
static inline float orient(float x,float y){
    float a=fabsf(x),b=fabsf(y);
    float z=min(a,b)/(max(a,b)+1.e-10f);
    float angle=z*(1.272f+z*z*(-.38f+z*z*.108f));
    if(a<b)angle=2.f-angle;
    if(x<0)angle=4.f-angle;
    if(y<0)angle=8.f-angle;
    return angle;
}
static inline void vote(float *c,int p,int q,float u,float v,float w){
    c[p]+=u*w;c[q]+=v*w;
}

// im = float HWC, desc = (ny-3)(nx-3) by (128+4), soft binning
extern "C" void dense_sift(const float* im,int H,int W,int C,int cell,float* desc){
    int nx=W/cell,ny=H/cell;
    int sw=W*C;
    vector<float> grid((nx+2)*(ny+2)*8);
    for(int r=1;r<H-1;r++){
        float y=(r+.5f-(H-ny*cell)*.5f)/cell+.5f;
        int j=int(y);float wy=y-j;
        for(int s=1;s<W-1;s++){
            const float* v=im+r*sw+s*C;
            float x=(s+.5f-(W-nx*cell)*.5f)/cell+.5f;
            int i=int(x);float wx=x-i;
            float dx=v[C]-v[-C],dy=v[sw]-v[-sw];
            for(int t=1;t<C;t++){
                float ax=v[t+C]-v[t-C],ay=v[t+sw]-v[t-sw];
                if(ax*ax+ay*ay>dx*dx+dy*dy){dx=ax;dy=ay;}
            }
            float a=orient(dx,dy);
            float m=sqrtf(dx*dx+dy*dy);
            int k=int(a);
            float b=(a-k)*m;
            int p=k&7,q=(k+1)&7;
            float *c=&grid[(j*(nx+2)+i)*8];
            vote(c,p,q,m-b,b,(1.-wx)*(1.-wy));
            vote(c+8,p,q,m-b,b,wx*(1.-wy));
            vote(c+(nx+2)*8,p,q,m-b,b,(1.-wx)*wy);
            vote(c+(nx+3)*8,p,q,m-b,b,wx*wy);
        }
    }
    float win[32];
    for(int i=0;i<32;i++)win[i]=(i<8||i>=24)?.75f:1.f;
    for(int r=1;r<=ny-3;r++)for(int s=1;s<=nx-3;s++){
        float l2=0.f,l1=0.f;
        for(int a=0;a<4;a++){
            const float* c=&grid[((r+a)*(nx+2)+s)*8];
            float u=(a==0||a==3)?.75f:1.f;
            for(int i=0;i<32;i++){
                float z=c[i]*u*win[i];
                desc[a*32+i]=z;
                l2+=z*z;
            }
        }
        float cap=.20f*sqrtf(l2);
        for(int i=0;i<128;i++){
            desc[i]=min(desc[i],cap);l1+=desc[i];
        }
        float scale=1.f/(l1+.3f*cell*cell);
        for(int i=0;i<128;i++)desc[i]=sqrtf(desc[i]*scale);
        desc[128]=.5f+(s-.5f*(nx-2))*cell/W;
        desc[129]=.5f+(r-.5f*(ny-2))*cell/H;
        desc[130]=log1pf(l1/(cell*cell*9));
        desc[131]=cell/sqrtf(W*H);
        desc+=132;
    }
}

// sparse accumulation of statistics: Z, Z*x, Z*x^2
extern "C" void moments(const float* X,const float* logits,const float* bias,const float* masks,int n,int k,int d,int nb,float* sums,float* wt){
    for(int i=0;i<n;i++){
        const float* L=logits+i*k;
        const float* x=X+i*d*2;
        float top=-1.e30f;
        for(int c=0;c<k;c++)top=max(top,L[c]+bias[c]);
        float pi[2048]; int ci[2048],a=0;
        float tot=0;
        for(int c=0;c<k;c++)if(L[c]+bias[c]>top-5.5f){
            float z=expf(L[c]+bias[c]-top);
            pi[a]=z;tot+=z; ci[a++]=c;
        }
        float inv=1.f/tot;
        for(int u=0;u<a;u++){
            int c=ci[u];float z=pi[u]*inv;
            for(int b=0;b<nb;b++){
                float h=masks[i*nb+b];if(h<=0)continue;
                float f=h*z;
                float* dst=sums+(b*k+c)*d*2;
                wt[b*k+c]+=f;
                for(int j=0;j<2*d;j++)dst[j]+=f*x[j];
            }
        }
    }
}

// tile into regular cells; color and texture statistics
extern "C" void dense_color(const float* im,int H,int W,int cell,int B,float* desc){
    int nx=W/cell,ny=H/cell;
    int sw=3*W,sx=(W-nx*cell)/2,sy=(H-ny*cell)/2;
    const int d=12;
    vector<float> grid(nx*ny*d);
    for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){
        float* c=grid.data()+(j*nx+i)*d;
        for(int v=0;v<cell;v++){
            int r=j*cell+v+sy;
            for(int u=0;u<cell;u++){
                int s=i*cell+u+sx;
                const float *x=im+r*sw+s*3;
                for(int a=0;a<3;a++){
                    c[a]+=x[a];c[a+3]+=x[a]*x[a];
                }
                if(s>0&&s<W-1&&r>0&&r<H-1){
                    float dx=x[3]-x[-3],dy=x[sw]-x[-sw];
                    float angle=orient(dx,dy);int t=int(angle);float f=angle-t;
                    float m=sqrtf(dx*dx+dy*dy);
                    c[6+(t&3)]+=m*(1-f);
                    c[6+((t+1)&3)]+=m*f;
                    for(int a=1;a<3;a++){
                        dx=x[a+3]-x[a-3];dy=x[a+sw]-x[a-sw];
                        c[9+a]+=sqrtf(dx*dx+dy*dy);
                    }
                }
            }
        }
        for(int t=0;t<d;t++)c[t]/=(cell*cell);
        for(int t=0;t<3;t++)c[t+3]=sqrtf(max(0.f,c[t+3]-c[t]*c[t]));
    }
    for(int j=0;j<=ny-B;j++)for(int i=0;i<=nx-B;i++){
        float energy=0;
        for(int v=0;v<B;v++)for(int u=0;u<B;u++){
            float *c=grid.data()+((j+v)*nx+i+u)*d;
            desc[0]=(c[0]-128)*.36f;
            for(int a=1;a<3;a++)desc[a]=c[a]-128;
            for(int a=3;a<d;a++)desc[a]=4*sqrtf(c[a]);
            desc[3]*=.8f;
            energy+=c[6]+c[7]+c[8]+c[9];
            desc+=d;
        }
        desc[0]=.5f+(i+.5f*(B-nx))*cell/W;
        desc[1]=.5f+(j+.5f*(B-ny))*cell/H;
        desc[2]=log1pf(energy/(B*B));
        desc[3]=cell/sqrtf(W*H);
        desc+=4;
    }
}

// Local HOG with block normalization. 8 unsigned, 4 low frequency polarity bins.
extern "C" void dense_hog(const float* im,int H,int W,int cell,int B,float* desc){
    int nx=W/cell,ny=H/cell;
    int C=3,sw=W*3;
    const int D=12;int row=(nx+2)*D;
    vector<float> grid((ny+2)*row);
    for(int r=1;r<H-1;r++){
        float y=(r+.5f-(H-ny*cell)*.5f)/cell+.5f;
        int j=int(y);float wy=y-j;
        for(int s=1;s<W-1;s++){
            const float* v=im+r*sw+s*C;
            float x=(s+.5f-(W-nx*cell)*.5f)/cell+.5f;
            int i=int(x);float wx=x-i;
            float dx=v[3]-v[-3],dy=v[sw]-v[-sw];
            for(int t=1;t<3;t++){
                float ax=v[t+3]-v[t-3],ay=v[t+sw]-v[t-sw];
                if(ax*ax+ay*ay>dx*dx+dy*dy){dx=ax;dy=ay;}
            }
            float a=orient(dx,dy)*2;
            float m=sqrtf(dx*dx+dy*dy);
            int k=int(a);
            float b=(a-k)*m;
            int p=k&7,q=(k+1)&7;
            float *c=grid.data()+j*row+i*D;
            float w0=(1-wx)*(1-wy),w1=wx*(1-wy),w2=(1-wx)*wy,w3=wx*wy;
            vote(c,p,q,m-b,b,w0);vote(c+D,p,q,m-b,b,w1);
            vote(c+row,p,q,m-b,b,w2);vote(c+row+D,p,q,m-b,b,w3);
            p=8+(dx<0);q=10+(dy<0);
            float u=fabsf(dx),v2=fabsf(dy);
            vote(c,p,q,u,v2,w0);vote(c+D,p,q,u,v2,w1);
            vote(c+row,p,q,u,v2,w2);vote(c+row+D,p,q,u,v2,w3);
        }
    }
    vector<float> energy((nx+2)*(ny+2));
    for(int j=0;j<ny+2;j++)for(int i=0;i<nx+2;i++){
        const float* c=grid.data()+j*row+i*D;float l2=0;
        for(int h=0;h<8;h++)l2+=c[h]*c[h];
        energy[j*(nx+2)+i]=l2;
    }
    vector<float> norm((nx+2)*(ny+2));
    for(int j=0;j<ny+1;j++)for(int i=0;i<nx+1;i++){
        int t=j*(nx+2)+i;
        norm[t]=1/sqrtf(energy[t]+energy[t+1]+energy[t+nx+2]+energy[t+nx+3]+1.f*cell*cell*cell*cell);
    }
    for(int j=1;j<=ny;j++)for(int i=1;i<=nx;i++){
        int t=j*(nx+2)+i;
        float *c=grid.data()+t*D;
        for(int h=0;h<D;h++){
            float z=c[h]*(h>=8?.61f:1.f);
            c[h]=min(.225f,z*norm[t])+min(.225f,z*norm[t-1])+min(.225f,z*norm[t-nx-2])+min(.225f,z*norm[t-nx-3]);
        }
    }
    for(int j=1;j<=ny-B+1;j++)for(int i=1;i<=nx-B+1;i++){
        float e=0;
        for(int v=0;v<B;v++){
            auto c=grid.data()+(j+v)*row+i*D;
            for(int u=0;u<B;u++)e+=sqrtf(energy[(j+v)*(nx+2)+i+u]);
            copy(c,c+B*D,desc);desc+=B*D;
        }
        desc[0]=.5f+(i-1+.5f*(B-nx))*cell/W;
        desc[1]=.5f+(j-1+.5f*(B-ny))*cell/H;
        desc[2]=log1pf(e/(B*B*cell*cell));
        desc[3]=cell/sqrtf(W*H);
        desc+=4;
    }
}

// Texture on Lab. Uniform LBP and extended local ternary statistics.
extern "C" void dense_texture(const float* im,int H,int W,int cell,int B,float* desc){
    int nx=W/cell,ny=H/cell;
    int sw=3*W,sx=(W-nx*cell)/2,sy=(H-ny*cell)/2;
    const int D=72;
    vector<float> grid(nx*ny*D);
    int lut[256],id=0;
    for(int k=0;k<256;k++){
        int z=((k<<1)&255)|(k>>7);
        lut[k]=__builtin_popcount(k^z)>2?58:id++;
    }
    const int inc[8]={3,sw+3,sw,sw-3,-3,-sw-3,-sw,-sw+3};
    for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){
        float* c=grid.data()+(j*nx+i)*D;
        float count=0;
        for(int v=0;v<cell;v++){
            int r=j*cell+v+sy;if(r<2||r>=H-2)continue;
            for(int u=0;u<cell;u++){
                int s=i*cell+u+sx;if(s<2||s>=W-2)continue;
                const float* x=im+r*sw+s*3;
                int h=0,l=0;
                for(int a=0;a<8;a++){
                    int t=inc[a];float z=(x[t]+x[2*t])*.5f-x[0];
                    h|=(z>3.5f)<<a;l|=(z<-3.5f)<<a;
                }
                c[lut[h]]+=1;c[lut[l]]+=1;
                float dx=x[3]-x[-3],dy=x[sw]-x[-sw];
                float a=orient(dx,dy),m=sqrtf(dx*dx+dy*dy);
                c[59+(int(a+.5f)&3)]+=m;
                c[63]+=m;
                for(int a=0;a<3;a++){
                    float z=x[a]-128;
                    c[64+a]+=z;c[67+a]+=z*z;
                }
                c[70]+=h==l;c[71]+=__builtin_popcount(l|h);count++;
            }
        }
        float a=1.f/max(1.f,count);
        for(int u=0;u<D;u++)c[u]*=a;
        for(int u=0;u<59;u++)c[u]=sqrtf(c[u]);
        for(int u=59;u<64;u++)c[u]=.12f*sqrtf(c[u]);
        for(int u=0;u<3;u++){
            c[67+u]=(u==0?.13f:.21f)*sqrtf(sqrtf(max(0.f,c[67+u]-c[64+u]*c[64+u])));
            c[64+u]*=u==0?.006f:.018f;
        }
        c[71]*=.12f;
    }
    for(int j=0;j<=ny-B;j++)for(int i=0;i<=nx-B;i++){
        float e=0;
        for(int v=0;v<B;v++){
            auto c=grid.data()+((j+v)*nx+i)*D;
            for(int u=0;u<B;u++)e+=c[u*D+63];
            copy(c,c+B*D,desc);desc+=B*D;
        }
        desc[0]=.5f+(i+.5f*(B-nx))*cell/W;
        desc[1]=.5f+(j+.5f*(B-ny))*cell/H;
        desc[2]=log1pf(e/(B*B)*19);
        desc[3]=cell/sqrtf(W*H);
        desc+=4;
    }
}
// Summaries of the distribution of colors, in tiles of an image
extern "C" void palettes(const uint8_t* Lab,const uint8_t* hsv,const float* F,int W,int H,int step,float *h,float *context){
    int lx[256],ux[256];
    for(int i=0;i<256;i++){
        lx[i]=i*7/256;
        ux[i]=max(0,min(8,int(4.5f+asinhf((i-128)/13.f)*2.1f)));
    }
    float hist[2*1024];
    const int N=7*9*9+20*5*4;
    for(int y=0;y<H;y+=step)for(int x=0;x<W;x+=step){
        float z=(x+step*.5f)/W-.5f,r=(y+step*.5f)/H-.5f;
        float focus=expf(-9*(z*z+r*r));
        fill(hist,hist+N,0.f);
        for(int i=y;i<y+step;i++)for(int j=x;j<x+step;j++){
            int t=(i*W+j)*3;auto q=Lab+t;auto u=hsv+t;
            int l=lx[q[0]],a=ux[q[1]],b=ux[q[2]];
            int bin=(l*9+a)*9+b;
            int hue=(u[0]+4)/9%20,sat=u[1]*4/256,val=u[2]*5/256;
            int b2=7*9*9+(val*4+sat)*20+hue;
            hist[bin]+=1;hist[b2]+=1;
            // tile color, local deviation, and local contrast
            auto c=F+t;
            int il=min(4,int(fabsf(q[0]-c[0])*.066f));
            int ic=min(4,int(hypotf(q[1]-c[1],q[2]-c[2])*.12f));
            context[bin*10+il]+=1+focus;
            context[bin*10+ic+5]+=1+focus;
        }
        for(int k=0;k<N;k++)if(hist[k]>0){
            float val=hist[k],v=sqrtf(val);
            float* t=h+k*12;
            t[0]+=val;t[1]+=val*focus;
            t[2]+=v;t[3]+=v*focus;
            t[4]=max(t[4],val);t[5]=max(t[5],val*focus);
            t[6]+=val*max(0.f,-r);t[7]+=val*max(0.f,r);
            t[8]+=val*z*z;t[9]+=val*r*r;
            t[10]+=val*val;t[11]+=val*val*focus;
        }
    }
}
