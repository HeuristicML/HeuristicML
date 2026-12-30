#include<bits/stdc++.h>
using namespace std;
typedef unsigned char u8;
// channel map of Lab colors, local gradients, normalized and raw gradient strengths
const int C=16,S=14,D=18;
const int Q=16;
extern "C" void channels(int h,int w,u8* im,float *out){
    // dims 2h,2w
    int W=w*2;
    vector<float> ch(h*w*C);
    for(int k=0;k<2;k++){
        int r=k?3:1;
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            float *f=ch.data()+(y*w+x)*C;
            for(int yy=2*y;yy<=2*y+1;yy++)for(int xx=2*x;xx<=2*x+1;xx++){
                auto a=&im[(yy*W+xx)*3];
                int left=-min(r,xx)*3,right=min(r,W-1-xx)*3,up=-min(r,yy)*W*3,dn=min(r,h*2-1-yy)*W*3;
                float dx=0,dy=0,m=0;
                for(int c=0;c<3;c++){
                    if(k==0)f[c]+=a[c]*.25f;
                    float u=a[right+c]-a[left+c],v=a[dn+c]-a[up+c];
                    if(c){u*=1.65f;v*=1.65f;}
                    if(u*u+v*v>m){dx=u;dy=v;m=u*u+v*v;}
                }
                m=sqrt(m)*.25f;
                float *p=f+k*6+4;
                p[0]+=m;
                // approximate orientation binning
                float absx=abs(dx),absy=abs(dy);
                float wt=(absx+absy<1e-4f?0:min(absx,absy)/max(absx,absy));
                wt=wt*(1.23f-.23f*wt);
                p[1+(absx>absy?0:2)]+=m*(1-wt);
                p[1+(dx*dy>=0?1:3)]+=m*wt;
            }
            f[3]=f[0];
        }
    }
    // local magnitude normalization
    vector<float> I((w+1)*(h+1));
    for(int k=0;k<2;k++){
        int d=k*6+4;
        for(int y=0;y<h;y++){
            float v=0;
            for(int x=0;x<w;x++){
                v+=ch[(y*w+x)*C+d];I[(y+1)*(w+1)+x+1]=I[y*(w+1)+x+1]+v;
            }
        }
        int r=k?5:4;
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int l=max(0,x-r),t=max(0,y-r),b=min(h,y+r+1),a=min(w,x+r+1);
            auto ii=[&](int x,int y){return I[y*(w+1)+x];};
            float mean=(ii(l,t)+ii(a,b)-ii(l,b)-ii(a,t))/((a-l)*(b-t));
            float *p=&ch[(y*w+x)*C+d];
            p[5]=p[0];
            float norm=32/(mean+(k?16:10));
            for(int i=0;i<5;i++)p[i]*=norm;
        }
    }
    // triangle smooth at feature step 2
    vector<float> row(w*C);
    for(int y=0;y<h;y++){
        auto p=ch.data()+y*w*C;
        for(int j=0;j<C*w;j++)row[j]=p[j]*.5f+(p[j-(y>0?w*C:0)]+p[j+(y+1<h?w*C:0)])*.25f;
        for(int x=0;x<w;x++)for(int i=0;i<C;i++)out[(y*w+x)*C+i]=row[x*C+i]*.5f+(row[max(x-1,0)*C+i]+row[min(w-1,x+1)*C+i])*.25f;
    }
}
struct Pos{int off,w;};
struct Feature{
    int code; // 8 bits x,y,c, x2,y2 (bit24)
    int pack(int x,int y,int c){return ((y+8)<<8)+((x+8)<<4)+c;}
    static int idx(int z,int w){return (((z>>8)&15)-8)*w+(z&255)-8*C;}
    float get(float* p,int w){return p[idx(code,w)]-(code>>24?p[idx(code>>12,w)]:0);}
    void gen(mt19937 &r){
        int c=r()%16;if(r()%3==0)c=(r()%2?4:10)+(r()%4==0?5:0);
        if(c==3)c=0;
        int s=(r()%2?5:8);
        int a=int(r()%(2*s))-s,b=int(r()%(2*s))-s;
        code=pack(a,b,c);
        if(r()%10<7){
            int x=int(r()%16)-8,y=int(r()%16)-8;
            if(r()%2){x=clamp(a+int(r()%11)-5,-8,7);y=clamp(b+int(r()%11)-5,-8,7);}
            code|=1<<24|pack(x,y,c)<<12;
        }
    }
};
struct Node{Feature f;float thresh;int child;};
struct Vec{float v[Q];void add(Vec&x){for(int i=0;i<Q;i++)v[i]+=x.v[i];}float norm(){float a=0;for(int i=0;i<Q;i++)a+=v[i]*v[i];return a;}};
struct Tree{
    float* X;Pos* pos;u8* mask;Node* nodes;float* votes;int nc=1,lc=0;mt19937 r;
    static const int M=600;
    float fval(int i,Feature f){Pos t=pos[i];return f.get(X+t.off,t.w);}
    bool split(int* id,int n, Node& node){
        int sz=min(n,M);
        Vec ys[M];
        for(int k=0;k<Q;k++){
            int a=r()%(S*S),b=r()%(S*S);
            if(r()%3==0){int y=a/S,x=a%S;y=clamp(y+int(r()%7)-3,0,S-1);x=clamp(x+int(r()%7)-3,0,S-1);b=y*S+x;}
            float sum=0;
            for(int i=0;i<sz;i++){
                auto p=mask+id[i]*S*S;
                sum+=ys[i].v[k]=float(p[a]!=p[b]);
            }
            float avg=sum/sz;
            for(int i=0;i<sz;i++)ys[i].v[k]-=avg;
        }
        float best=.0001f;
        float fv[M];
        int trials=n<75?50:92;
        for(int j=0;j<trials;j++){
            Feature f;f.gen(r);
            const int B=10;
            for(int i=0;i<sz;i++)fv[i]=fval(id[i],f);
            auto mm=minmax_element(fv,fv+min(28,sz));
            float lo=*mm.first,hi=*mm.second;
            if(hi-lo<.5f)continue;
            float a=lo-(hi-lo)*.08f,b=B/(hi-a);
            Vec hist[B]={};int cnt[B]={};
            for(int i=0;i<sz;i++){
                int k=clamp(int((fv[i]-a)*b),0,B-1);
                hist[k].add(ys[i]);cnt[k]++;
            }
            int l=0;Vec y={};
            for(int k=0;k<B-1;k++){
                l+=cnt[k];y.add(hist[k]);
                if(l>=8 && sz-l>=8){
                    float gain=y.norm()/(l*(sz-l));
                    if(gain>best){best=gain;node={f,a+(k+1)/b,0};}
                }
            }
        }
        return best>.0001f;
    }
    void grow(int* id,int n,int cur,int depth){
        auto& node=nodes[cur];
        if(n>=28 && depth<18 && split(id,n,node)){
            int l=partition(id,id+n,[&](int i){return fval(i,node.f)<node.thresh;})-id;
            if(l>=7 && n-l>=7){
                int c=node.child=nc;nc+=2;
                grow(id,l,c,depth+1);grow(id+l,n-l,c+1,depth+1);return;
            }
        }
        node.child=-lc;
        auto out=votes+lc++*S*S;
        fill(out,out+S*S,0.f);
        for(int i=0;i<n;i++){
            auto p=mask+id[i]*S*S;
            for(int y=0;y<S-1;y++)for(int x=0;x<S-1;x++){
                int z=y*S+x;
                out[z]+=p[z]!=p[z+1] || p[z]!=p[z+S];
            }
        }
        for(int i=0;i<S*S;i++)out[i]/=n;
    }
};
extern "C" int maketree(int n,int seed,float *x,Pos *pos,u8 *mask,int *ids,Node* nodes,float* votes){
    Tree tree{x,pos,mask,nodes,votes};tree.r.seed(seed);tree.grow(ids,n,0,0);return tree.lc;
}
extern "C" void predict(int h,int w,int stride,float* X,int nt,int use,Node** trees,float** votes,float* out){
    int W=w*2+2*S;
    vector<Node> nodes;
    vector<int> root(nt);
    for(int i=0;i<nt;i++){
        root[i]=nodes.size();int m=0;
        for(int j=0;j<=m;j++){
            Node a=trees[i][j];
            if(a.child>0)m=max(m,a.child+1);
            if(a.child>0){a.child+=root[i];
                int code=a.f.code;int u=Feature::idx(code,stride),v=code>>24?Feature::idx(code>>12,stride):0;
                if(stride<=4000){a.f.code=(u&65535)|(unsigned(v)<<16);if((code>>24) && !v)a.f.code=(u&65535)|(1<<16);}
            }
            nodes.push_back(a);
        }
    }
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        float* p=X+(8+y)*stride+(8+x)*C;
        int t0=((x%2)+2*y)*use%nt;
        for(int j=0;j<use;j++){
            int t=(t0+j)%nt;
            auto a=nodes.data()+root[t];
            while(a->child>0){
                int f=a->f.code;
                float v=stride<=4000?p[(short)f]-(f>>16?p[f>>16]:0):a->f.get(p,stride);
                a=nodes.data()+a->child+(v>=a->thresh);
            }
            float* src=votes[t]+(-a->child)*S*S;
            float* dst=out+(y*2+1+S/2)*W+x*2+1+S/2;
            for(int r=0;r<S;r++)for(int s=0;s<S;s++)dst[r*W+s]+=src[r*S+s];
        }
    }
}
