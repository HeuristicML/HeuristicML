#include<bits/stdc++.h>
using namespace std;
struct Hist {float x[8];};
struct Color {float f[5];};
const int C=4;
using u8=unsigned char;
struct LUT{
    struct Bin{float r,s;int k,j;};
    Bin b[512*512];
    int lbp[256];
    LUT(){
        for(int y=-255;y<=255;y++)for(int x=-255;x<=255;x++){
            float t=atan2f(y,x)*(4/M_PI)+8;
            int k=t;t-=k;
            float m=sqrtf(y*y+x*x);
            b[(y+255)*512+x+255]={m*(1-t),m*t,k&7,(k+1)&7};
        }
        for(int i=0;i<256;i++)lbp[i]=__builtin_popcount((i^(i<<1|i>>7))&255)>2?9:__builtin_popcount(i);
    }
} lut;
extern "C" void patches(int h,int w,const u8* a,float* sift,float* col){
    // h,w are grid dimensions, image is Lab with one-pixel rim
    int H=h*C,W=w*C,R=(W+2)*3;
    vector<Hist> grad(W*H);
    vector<Color> cf(h*w);
    vector<float> lb(h*w*12);
    bool color=(col!=nullptr);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        float *v=&lb[(y*w+x)*12];
        float L=0,U=0,V=0,LL=0,UV=0;
        for(int dy=0;dy<C;dy++)for(int dx=0;dx<C;dx++){
            int i=x*C+dx,j=y*C+dy;
            auto p=a+(j+1)*R+(i+1)*3;
            int u=p[3]-p[-3],z=p[R]-p[-R];
            auto b=lut.b[(z+255)*512+u+255];
            auto &g=grad[j*W+i];g.x[b.k]=b.r;g.x[b.j]=b.s;
            if(color){
                float l=p[0],u=int(p[1])-128,k=int(p[2])-128;
                L+=l;U+=u;V+=k;LL+=l*l;UV+=u*u+k*k;
                int c=p[0];
                int m=(p[-3]>c)|((p[-3-R]>c)<<1)|((p[-R]>c)<<2)|((p[3-R]>c)<<3)|((p[3]>c)<<4)|((p[R+3]>c)<<5)|((p[R]>c)<<6)|((p[R-3]>c)<<7);
                v[lut.lbp[m]]+=1;
                float mag=b.r+b.s;
                v[10]+=mag<=5;v[11]+=mag>40;
            }
        }
        if(color){
            L/=16;U/=16;V/=16;
            cf[y*w+x]={L,U,V,sqrtf(max(.0f,LL/16-L*L)),sqrtf(max(.0f,UV/16-U*U-V*V))};
        }
    }
    // bilinear spatial bins
    vector<Hist> rows(H*w),cells(h*w);
    auto dot=[](Hist& dst,const Hist* in,int i,int N,int step){
        int r[8];
        for(int j=0;j<8;j++)r[j]=clamp(i+j-2,0,N-1)*step;
        for(int k=0;k<8;k++){
            dst.x[k]=(in[r[0]].x[k]+in[r[7]].x[k])+(in[r[1]].x[k]+in[r[6]].x[k])*3+(in[r[2]].x[k]+in[r[5]].x[k])*5+(in[r[3]].x[k]+in[r[4]].x[k])*7;
        }
    };
    for(int j=0;j<H;j++)for(int i=0;i<w;i++)dot(rows[j*w+i],&grad[j*W],4*i,W,1);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++)dot(cells[y*w+x],&rows[x],4*y,H,w);
    const float GW[4]={.755f,1,1,.755f};
    for(int y=1;y<h;y++)for(int x=1;x<w;x++){
        float l=0;
        if(color)fill(col+80,col+128,0);
        for(int u=0;u<4;u++)for(int v=0;v<4;v++){
            int z=clamp(y+u-2,0,h-1)*w+clamp(x+v-2,0,w-1);
            int k=u*4+v;
            auto& a=cells[z];
            for(int i=0;i<8;i++)sift[k*8+i]=a.x[i]*(GW[u]*GW[v]);
            if(color){
                float* f=col+k*5;
                for(int i=0;i<5;i++)f[i]=cf[z].f[i];
                l+=f[0];
                float *t=col+80+((u>>1)*2+(v>>1))*12;
                for(int i=0;i<12;i++)t[i]+=lb[z*12+i];
            }
        }
        float ss=0;
        for(int j=0;j<128;j++)ss+=sift[j]*sift[j];
        float cap=.207f*sqrtf(ss),sum=0;
        for(int j=0;j<128;j++){sift[j]=min(cap,sift[j]);sum+=sift[j];}
        // square-rooted histogram with a contrast floor
        float r=1.f/max(sum,42000.f);
        for(int j=0;j<128;j++)sift[j]=sqrtf(sift[j]*r);
        if(color){
            float avg=l/16;
            for(int j=0;j<80;j+=5){
                col[j]=.42f*(col[j]-avg)+.16f*(avg-128);
                col[j+1]*=.96f;col[j+2]*=.96f;
                col[j+3]=sqrtf(1+col[j+3])*8;
                col[j+4]=sqrtf(1+col[j+4])*12;
            }
            for(int j=80;j<128;j++)col[j]=sqrtf(col[j])*12.f;
            col+=128;
        }
        sift+=128;
    }
}
