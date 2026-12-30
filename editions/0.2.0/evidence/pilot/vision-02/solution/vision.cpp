// Local image descriptors and soft visual word pooling
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstring>
using namespace std;

// map a first difference to a vector of oriented weighted votes
static inline void orient(float x,float y,float *o, int sign=1){
    float a=fabsf(x), b=fabsf(y);
    float mag=sqrtf(a*a+b*b+1.e-10f);
    float t=min(a,b)/max(max(a,b),1.e-9f);
    t*=1.20f-0.20f*t*t;
    if(b>a) t=2-t;
    if(x<0) t=4-t;
    if(y<0) t=8-t;
    if(sign==0) t*=2;
    int p=(int)t;
    t-=p;
    o[p&7]+=(1.f-t)*mag;
    o[(p+1)&7]+=t*mag;
}
// Same-size triangle filter, radius 4
static void tri(int w,int h,int c,const float *a,float *b,float *m){
    int st=w*c;
    for(int y=3;y<h-3;y++){
        const float *p=a+y*st; float *q=m+y*st;
        for(int j=0;j<st;j++) q[j]= (p[j-st*3]+p[j+st*3]) + (p[j-st*2]+p[j+st*2])*2.f + (p[j-st]+p[j+st])*3.f + p[j]*4.f;
        int n=st-3*c;
        for(int j=3*c;j<n;j++) b[y*st+j]=(q[j-c*3]+q[j+c*3]) + (q[j-c*2]+q[j+c*2])*2.f + (q[j-c]+q[j+c])*3.f + q[j]*4.f;
    }
}
static float sift_norm(float *u,int n){
    float v=0,z=0;
    for(int j=0;j<n;j++)v+=u[j]*u[j];
    v=sqrtf(v);
    float cap=.20f*v;
    for(int j=0;j<n;j++){u[j]=min(u[j],cap);z+=u[j];}
    z=1.f/(z+100.f);
    for(int j=0;j<n;j++)u[j]=sqrtf(u[j]*z);
    return v;
}
// returns number of descriptors. mode: 0 dense SIFT, 1 local color stats
extern "C" int describe(int mode,const unsigned char *image,int w,int h,int step,int flip,float level,float *out,float *pos) {
    if(w<19||h<19) return 0;
    const int c=mode==0?8:mode==1?6:mode==2?14:20, n=w*h;
    vector<float> a(c*n),b(c*n),m(c*n);
    int count=0;
    if(mode==0){
        for(int i=w+1;i<n-w-1;i++){
            float dx=(float)image[i+1]-image[i-1],dy=(float)image[i+w]-image[i-w];
            orient(dx,dy,&a[i*c]);
        }
    } else if(mode==1){
        for(int i=0;i<n;i++){
            float r=image[3*i+2],g=image[3*i+1],bl=image[3*i];
            float l=(r+2*g+bl)*.25f-128.f,u=(r-g)*.70f,v=(r+g-2*bl)*.40f;
            float *z=&a[i*c];
            z[0]=l;z[1]=u;z[2]=v;z[3]=l*l;z[4]=u*u;z[5]=v*v;
        }
    }
    if(mode==2){
        // Mixed shape/texture/color descriptor. Unsigned color gradients + statistics of opponent channels.
        for(int i=w+1;i<n-w-1;i++){
            float *z=&a[i*c];
            const auto *im=image+i*3;
            float dx=0,dy=0;
            for(int j=0;j<3;j++){
                float du=(float)im[3+j]-im[-3+j],dv=(float)im[w*3+j]-im[-w*3+j];
                if(du*du+dv*dv>dx*dx+dy*dy){dx=du;dy=dv;}
            }
            orient(dx,dy,z,0);
            float r=im[2],g=im[1],b=im[0];
            float l=(r+2*g+b)*.25f,il=160.f/(l+64.f);
            float u=(r-g)*.70f*il,v=(r+g-2*b)*.40f*il;
            l-=128.f;
            z[8]=l;z[9]=u;z[10]=v;z[11]=l*l;z[12]=u*u;z[13]=v*v;
        }
    }
    if(mode==3){
        for(int i=w+1;i<n-w-1;i++){
            float *z=&a[i*c]; const auto *im=image+i*3;
            float b=im[0], g=im[1], r=im[2];
            float db=im[3]-im[-3],dg=im[4]-im[-2],dr=im[5]-im[-1];
            float eb=im[w*3]-im[-w*3],eg=im[w*3+1]-im[-w*3+1],er=im[w*3+2]-im[-w*3+2];
            float dx=(dr+dg*2+db)*.25f,dy=(er+eg*2+eb)*.25f;
            orient(dx,dy,z);
            z[8]=max(0.f,dr-dg);z[9]=max(0.f,dg-dr);z[10]=max(0.f,er-eg);z[11]=max(0.f,eg-er);
            z[12]=max(0.f,dr+dg-2*db);z[13]=max(0.f,2*db-dr-dg);
            z[14]=max(0.f,er+eg-2*eb);z[15]=max(0.f,2*eb-er-eg);
            z[16]=(r+2*g+b)*.25f;z[17]=r-g;z[18]=(r+g)*.5f-b;
            z[19]=fabsf(im[4]+im[-2]+im[3*w+1]+im[-3*w+1]-4*g);
        }
    }
    tri(w,h,c,a.data(),b.data(),m.data());
    int sx=3+(w-19)%step/2,sy=3+(h-19)%step/2;
    for(int y=sy;y<h-15;y+=step)for(int x=sx;x<w-15;x+=step){
        float *q=out;
        for(int u=0;u<4;u++){
            const float *p=&b[((y+4*u)*w+x)*c];
            for(int v=0;v<4;v++,q+=c,p+=4*c){
                if(mode==3) for(int j=0;j<20;j++)q[j]=p[j];
                if(mode==0||mode==2) for(int j=0;j<8;j++) q[j]=p[j];
                if(mode==2) for(int j=8;j<11;j++){
                    float t=p[j]/256.f;
                    q[j]=t*(j==8?.0042f:.009f);
                    q[j+3]=sqrtf(max(0.f,p[j+3]/256.f-t*t)+1.f)*(j==8?.010f:.020f);
                }
                if(mode==1) for(int j=0;j<3;j++){
                    float t=p[j]/256.f;
                    q[j]=t*(j==0?.43f:1.f);
                    q[j+3]=sqrtf(max(0.f,p[j+3]/256.f-t*t)+.5f)*(j==0?1.1f:1.65f);
                }
            }
        }
        float cn=0;
        if(mode==3){
            float lum=0,agg[5]={};
            for(int i=0;i<16;i++){
                float *v=out+i*20;
                for(int j=0;j<8;j++)agg[0]+=v[j];
                for(int j=8;j<12;j++)agg[1]+=v[j];
                for(int j=12;j<16;j++)agg[2]+=v[j];
                lum+=v[16];agg[3]+=v[19];
            }
            float r=6200.f+.18f*agg[0];
            float f0=20.f/(agg[0]+6800.f),f1=6.0f/(agg[1]+.82f*r),f2=6.0f/(agg[2]+1.24f*r),f3=3.3f/(agg[3]+r);
            cn=logf(agg[0]/68000.f+.05f);
            for(int i=0;i<16;i++){
                float *v=out+i*20;
                for(int j=0;j<8;j++)v[j]=sqrtf(min(1.f,v[j]*f0));
                for(int j=8;j<12;j++)v[j]=sqrtf(min(1.f,v[j]*f1));
                for(int j=12;j<16;j++)v[j]=sqrtf(min(1.f,v[j]*f2));
                v[16]=(v[16]-.68f*lum/16)/256.f*.005f;
                v[17]*=.0048f/256.f;
                v[18]*=.0048f/256.f;
                v[19]=sqrtf(v[19]*f3);
            }
        }
        if(mode==2){
            float total=0.f,sums[16];
            for(int i=0;i<16;i++){
                float v=0.f;
                for(int j=0;j<8;j++)v+=out[14*i+j];
                sums[i]=v;
                total+=v;
            }
            for(int i=0;i<16;i++){
                float f=1.72f/(sums[i]+total/26.f+1280.f);
                for(int j=0;j<8;j++)out[14*i+j]=sqrtf(out[14*i+j]*f);
            }
            cn=logf(total/100000.f+.05f);
        }
        if(mode==0){
            float z=sift_norm(out,128);
            if(z<300.f)continue;
            cn=logf(z/16000.f+0.025f);
        }
        float X=(x+6.5f)/w-.5f,Y=(y+6.5f)/h-.5f;
        pos[0]=X;pos[1]=Y;pos[2]=level;pos[3]=cn;
        count++;pos+=4;out=q;
        if(flip){
            const float *r=out-16*c;
            for(int i=0;i<16;i++)for(int j=0;j<c;j++) *out++=r[(i^3)*c+(mode==0?((4-j)&7):mode==2&&j<8?((8-j)&7):mode==3?(j<8?((4-j)&7):j<16&&(j%4<2)?(j^1):j):j)];
            pos[0]=-X;pos[1]=Y;pos[2]=level;pos[3]=cn;pos+=4;
            count++;
        }
    }
    return count;
}

// input: vectorized log likelihoods (constant offsets per sample arbitrary)
// computes 0th, 1st and diagonal 2nd moment sufficient statistics
// at 1, 2 or 5 spatial pooling masks, possibly with coordinates appended
extern "C" float collect(int ns,int d,int D,int k,int B,float beta,const float *l,const float *x,const float *p,float *s){
    const int M=2*D+1;
    float score=0;
    vector<float> acc((size_t)B*k*(2*D)),counts(B*k), vec(2*D),tmp(k);
    vector<int> id(k);
    for(int i=0;i<ns;i++,l+=k,x+=d){
        float vmax=-1e25f;
        for(int j=0;j<k;j++)vmax=max(vmax,l[j]);
        score+=vmax;
        int m=0;
        float z=0.f;
        for(int j=0;j<k;j++){
            float t=beta*(l[j]-vmax);
            if(t<-7.f)continue;
            tmp[m]=expf(t);z+=tmp[m];id[m++]=j;
        }
        float w[6]={1.f};
        for(int a=0;a<d;a++) vec[a]=x[a];
        if(D>d){
            float u=p[4*i],v=p[4*i+1];
            float rad=u*u+v*v;
            vec[d]=u*3.7f;vec[d+1]=v*3.7f;
            vec[d+2]=(rad-.14f)*10.f;
            vec[d+3]=(p[4*i+2]-1.65f)*.78f;
            if(B>=2){ // central object-weighted
                w[1]=min(1.f,max(0.f,(.140f-rad)*16.f));
            }
            if(B==3){
                w[1]=p[ns*4+2*i];w[2]=p[ns*4+2*i+1];
            }
            if(B>=5){ // overlapping strips
                w[2]=min(1.f,max(0.f,(-v-.08f)*6.f));
                w[3]=min(1.f,max(0.f,(.25f-fabsf(v))*6.f));
                w[4]=min(1.f,max(0.f,(v-.08f)*6.f));
            }
        }
        for(int a=0;a<D;a++)vec[D+a]=vec[a]*vec[a];
        z=1.f/z;
        for(int j=0;j<m;j++){
            int t=id[j];
            float wz=tmp[j]*z;
            for(int b=0;b<B;b++,t+=k) if(w[b]>0.f){
                float weight=w[b]*wz;
                counts[t]+=weight;
                float *q=&acc[t*(2*D)];
                for(int a=0;a<2*D;a++) q[a]+=weight*vec[a];
            }
        }
    }
    for(int i=0;i<B*k;i++){
        s[M*i]=counts[i];
        for(int a=0;a<2*D;a++) s[M*i+1+a]=acc[i*(2*D)+a];
    }
    return score;
}

// Smooth color histograms
namespace col {
struct Discrete {
    int n; float t;
    Discrete(float x,int k){x=max(0.f,min((float)k-1.00001f,x));n=int(x); t=x-n;}
    inline float f(int i) const {return i==1?t:1.f-t;}
};
static inline void add(float *hist,const int k1,const int k2,const int k3,float x,float y,float z, float w=1.f){
    Discrete a(x,k1),b(y,k2),c(z,k3);
    for(int i=0;i<2;i++)for(int j=0;j<2;j++){
        float v=w*a.f(i)*b.f(j);
        int t=((a.n+i)*k2+b.n+j)*k3+c.n;
        hist[t]+=v*c.f(0);hist[t+1]+=v*c.f(1);
    }
}
}
extern "C" void colors(const unsigned char *im,int w,int h,const float *attention,float *out){
    const int N=36,K0=N*4*5, K1=9*9*8,D=K0+K1+4*12;
    for(int y=0;y<h;y++)for(int x=0;x<w;x++,im+=3,attention+=2){
        float xx=(x+.5f)/w-.5f,yy=(y+.5f)/h-.5f;
        float rad=xx*xx+yy*yy;
        float ctr=expf(-16.f*rad);
        float a=attention[0],b=attention[1];
        float levels[8]={1.f,ctr, (.025f+ctr)*a, (.10f+ctr)*b,
            min(1.f,max(0.f,(-yy-.10f)*6.f)),min(1.f,max(0.f,(.25f-fabsf(yy))*6.f)),min(1.f,max(0.f,(yy-.10f)*6.f)),.01f+powf(ctr,2.f)};
        float u=im[2],v=im[1],z=im[0];
        float hi=max(max(u,v),z),lo=min(min(u,v),z),c=hi-lo;
        float hue=0.f;
        if(c>0){
            if(hi==u)hue=(v-z)/c;
            else if(hi==v)hue=2+(z-u)/c;
            else hue=4+(u-v)/c;
            if(hue<0)hue+=6.f;
        }
        float s=c/(.56f*hi+65.f),l=(u+2*v+z)*.25f;
        float opp1=asinhf((u-v)/(.15f*hi+24.f))*1.90f+4.f;
        float opp2=asinhf((u+v-2*z)*.58f/(.15f*hi+24.f))*1.90f+4.f;
        float tgray=max(0.f,min(1.f,(s-.07f)*6.f));
        float hbin=hue*(N/6.f);int h0=int(hbin);hbin-=h0;
        int j0=h0*20,j1=((h0+1)%N)*20;
        for(int k=0;k<8;k++) if(levels[k]>0.f){
            float *p=out+D*k;float q=levels[k];
            col::add(p+K0,9,9,8,opp1,opp2,l/34.f,q);
            col::Discrete c1(s*4.f-.7f,4),c2(hi/57.f,5);
            if(tgray>0.f)for(int i=0;i<2;i++) for(int j=0;j<2;j++){
                float f=tgray*c1.f(i)*c2.f(j)*q;
                int ix=(c1.n+i)*5+c2.n+j;
                p[ix+j0]+=f*(1-hbin);p[ix+j1]+=f*hbin;
            }
            col::Discrete c3(l*.045f,12);
            q*=1.f-tgray;
            p[K0+K1+c3.n]+=q*c3.f(0);p[K0+K1+c3.n+1]+=q*c3.f(1);
            col::Discrete hc(hue*2.f,13);
            for(int i=0;i<3;i++){
                q=levels[k]*min(.1f,max(0.f,s-(.23f+.24f*i)))*10.f;
                p[K0+K1+12*(i+1)+hc.n]+=q*hc.f(0);
                p[K0+K1+12*(i+1)+(hc.n+1)%12]+=q*hc.f(1);
            }
        }
    }
}

// Patch structure, texture patterns and self-similarity
extern "C" int patterns(int mode,const unsigned char *image,int w,int h,int step,int flip,float level,float *out,float *pos) {
    if(w<19||h<19)return 0;
    const int c=16,n=w*h,D=16*c+120;
    vector<float>a(c*n),b(c*n),m(c*n);
    vector<int> grey(n);
    for(int i=0;i<n;i++)grey[i]=(image[3*i]+2*image[3*i+1]+image[3*i+2]+2)/4;
    int count=0;
    for(int i=w+1;i<n-w-1;i++){
        float *z=&a[i*c]; auto *p=image+3*i;
        float l=grey[i],r=p[2],g=p[1],bb=p[0];
        z[0]=l;z[1]=(r-g)*.66f;z[2]=(.5f*(r+g)-bb)*.68f;z[3]=l*l;
        float dx=grey[i+1]-grey[i-1],dy=grey[i+w]-grey[i-w];
        z[4]=abs(dx);z[5]=abs(dy);z[6]=abs(dx+dy)*.7071f;z[7]=abs(dx-dy)*.7071f;
        int ids[8]={i+1,i+w+1,i+w,i+w-1,i-1,i-w-1,i-w,i-w+1};
        int bits=0;
        for(int k=0;k<8;k++) bits|=(grey[ids[k]]>grey[i])<<k;
        int num=__builtin_popcount(bits),trans=__builtin_popcount((bits^((bits*2)|(bits>>7)))&255);
        // group patterns by the number of transitions, sign and strength
        int lap=4*grey[i]-grey[i-1]-grey[i-w]-grey[i+1]-grey[i+w];
        int cl=(trans<=2?(num<=1?0:num>=7?1:num==4?4:num<4?2:3):trans==4?5:6);
        z[8+cl]=1.f;z[15]=sqrtf(abs(lap));
    }
    tri(w,h,c,a.data(),b.data(),m.data());
    int sx=3+(w-19)%step/2,sy=3+(h-19)%step/2;
    for(int y=sy;y<h-15;y+=step)for(int x=sx;x<w-15;x+=step){
        float q[16][16],sum=0.f,mean=0.f;
        for(int i=0;i<16;i++){
            float *v=&b[((y+4*(i>>2))*w+x+4*(i&3))*c],*t=q[i];
            for(int j=0;j<16;j++)t[j]=v[j]*(1.f/256.f);
            t[3]=sqrtf(max(1.f,t[3]-t[0]*t[0]));
            sum+=t[3];mean+=t[0];
        }
        float scale=1.f/(14+sum*.09f);
        for(int i=0;i<16;i++){
            float *t=q[i],*a=out+c*i;
            a[0]=(t[0]-mean*.055f)*.12f*scale;
            a[1]=t[1]*.006f;a[2]=t[2]*.006f;
            a[3]=logf(t[3]+2.f)*.19f;
            float d=0.f;
            for(int j=4;j<8;j++)d+=t[j];
            float f=1.f/(d+sum*.068f+8.f);
            for(int j=4;j<8;j++)a[j]=sqrtf(t[j]*f);
            for(int j=8;j<15;j++)a[j]=sqrtf(t[j]);
            a[15]=logf(1.f+t[15])*.32f;
        }
        float *r=out+256;
        for(int i=0;i<16;i++)for(int j=0;j<i;j++){
            float x=q[i][0]-q[j][0], y=q[i][1]-q[j][1],z=q[i][2]-q[j][2],s=q[i][3]-q[j][3];
            float d=x*x*.55f+y*y+z*z+.90f*s*s;
            *r++=.48f/(1.f+scale*scale*d);
        }
        float X=(x+6.5f)/w-.5f,Y=(y+6.5f)/h-.5f;
        pos[0]=X;pos[1]=Y;pos[2]=level;pos[3]=logf(0.05f+sum/348.f);
        count++;pos+=4;out=r;
        if(flip){
            const float *z=out-D;
            for(int i=0;i<16;i++)for(int j=0;j<16;j++)*out++=z[16*(i^3)+(j==6||j==7?(j^1):j)];
            for(int i=0;i<16;i++)for(int j=0;j<i;j++){
                int a=max(i^3,j^3),b=min(i^3,j^3);*out++=z[256+(a*(a-1))/2+b];
            }
            pos[0]=-X;pos[1]=Y;pos[2]=level;pos[3]=pos[-1];pos+=4;
            count++;
        }
    }
    return count;
}
