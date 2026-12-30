#include <bits/stdc++.h>
using namespace std;
struct Box {
 int l,t,r,b;
 int w()const{return r-l;}int h()const{return b-t;}int area()const{return w()*h();}
 float iou(const Box &a)const {int dx=min(a.r,r)-max(a.l,l);if(dx<=0)return 0;int dy=min(a.b,b)-max(a.t,t);if(dy<=0)return 0;float s=dx*dy;return s/(area()+a.area()-s);}
};
struct Cand:Box{float score;bool operator<(const Cand&a)const{return score>a.score;}};
struct Map{
 int w,h;
 vector<float>a;
 Map(int w=0,int h=0):w(w),h(h),a((w+1)*(h+1)){}
 float&at(int x,int y){return a[(w+1)*y+x];}
 void add(int x,int y,float v){at(x+1,y+1)+=v;}
 void make(){
    for(int y=0;y<h;y++){
        float v=0;for(int x=0;x<w;x++){v+=at(x+1,y+1);at(x+1,y+1)=v+at(x+1,y);}
    }
 }
 float sum(int x,int y,int u,int v){return at(u,v)-at(x,v)+at(x,y)-at(u,y);}
 float sum(Box a){return sum(a.l,a.t,a.r,a.b);}
};
struct Pixel{float x=0,y=0,w=0;};
struct Seg:Box{int x,y;float s;};
struct Cross{short x,y;int id;float s;};
struct Proposer{
 int w,h;
 Map val,raw,ori[2],sz[2],eng,total;
 vector<vector<Cross>> xseg,yseg;
 vector<Seg>seg;vector<int>used;int it=0;
 vector<float> norm;
 float av,sd;
 Proposer(int w,int h):w(w),h(h),val(w,h),raw(w,h),ori{Map(w,h),Map(w,h)},sz{Map(w,h),Map(w,h)},eng(w,h),total(w,h),xseg(w+1),yseg(h+1),norm(w+h+5){
    for(int i=1;i<=w+h;i++)norm[i]=1.f/powf(i,1.40f);
 }
 void make(float* e,float* g){
    int n=w*h;
    vector<Pixel> edge(n);vector<int> order;
    double a=0,b=0;for(int i=0;i<n;i++){a+=e[i];b+=e[i]*e[i];}
    av=a/n;sd=sqrt(max(0.,b/n-av*av));
    float thr=min(.062f,.023f+.5f*av);
    for(int y=2;y<h-2;y++)for(int x=2;x<w-2;x++){
        int z=y*w+x;float v=e[z];raw.add(x,y,v);if(v<thr)continue;
        float *q=g+z;
        // dominant eigenvector of -Hessian
        float xx=2*q[0]-q[-2]-q[2],yy=2*q[0]-q[-2*w]-q[2*w],xy=q[w-1]+q[1-w]-q[w+1]-q[-w-1];
        float f=xx-yy,ab=abs(f);float d=sqrtf(f*f+xy*xy);if(d+xx+yy<0.0001f)continue;
        float u=xy/(ab+d+1.e-9f);int s=(u<0?-1:1)*(f<0?1:w),t=f<0?w:1;u=abs(u);
        if((e[z+t]+(e[z+t+s]-e[z+t])*u)>v||(e[z-t]+(e[z-t-s]-e[z-t])*u)>v)continue;
        float dx=u/sqrtf(1+u*u),dy=1/sqrtf(1+u*u);if(xy<0)dx=-dx;if(f<0)swap(dx,dy);
        float wt=(v-.021f)*16;wt=wt*sqrtf(max(.0f,wt));
        orient(z,x,y,dx,dy,wt);
        edge[z]={-dx,dy,wt};order.push_back(z);
    }
    sort(order.begin(),order.end(),[&](int i,int j){return edge[i].w>edge[j].w;});
    // grow chains following the contour in both directions, within a curvature limit
    for(int z:order){
        Pixel s=edge[z];if(!s.w)continue;
        int x0=z%w,y0=z/w;
        Box bounds{x0,y0,x0+1,y0+1};
        float vx=s.w*x0,vy=s.w*y0,ww=s.w;
        edge[z].w=0;
        for(float side:{-1.f,1.f}){
            float u=side*s.x,v=side*s.y;
            int p=z,x=x0,y=y0;
            for(int k=0;k<45;k++){
                int j=0;float best=.05f;
                for(int dy=-2;dy<=2;dy++)for(int dx=-2;dx<=2;dx++){
                    int dd=dx*dx+dy*dy;if(dd==0 || dd>5)continue;
                    auto a=edge[p+dy*w+dx];if(a.w<=0)continue;
                    float cost=(dx*u+dy*v)/sqrtf(dd);
                    float turn=abs(a.x*u+a.y*v);
                    if(cost<.52f||turn<.69f||abs(s.x*a.x+s.y*a.y)<.46f)continue;
                    cost=cost+turn-.095f*dd+.16f*min(a.w,1.5f)-1.31f;
                    if(cost>best){best=cost;j=dy*w+dx;}
                }
                if(!j)break;
                p+=j;x=p%w;y=p/w;
                auto t=edge[p];edge[p].w=0;
                vx+=t.w*x;vy+=t.w*y;ww+=t.w;
                bounds.l=min(bounds.l,x);bounds.r=max(bounds.r,x+1);bounds.t=min(bounds.t,y);bounds.b=max(bounds.b,y+1);
                float a=(u*t.x+v*t.y>=0?1.f:-1.f);u=t.x*a;v=t.y*a;
            }
        }
        int x=int(vx/ww+.5f),y=int(vy/ww+.5f);
        float sc=max(.02f*ww,ww-.52f);
        int id=seg.size();seg.push_back({bounds,x,y,sc});
        val.add(x,y,sc);sz[0].add(x,y,ww*.5);sz[1].add(x,y,ww*min(ww,40.f));
        if(sc>.15f){
            Cross p{short(x),short(y),id,sc};
            for(int i=bounds.l+1;i<bounds.r;i++)xseg[i].push_back(p);
            for(int i=bounds.t+1;i<bounds.b;i++)yseg[i].push_back(p);
        }
    }
    used.resize(seg.size());val.make();raw.make();ori[0].make();ori[1].make();sz[0].make();sz[1].make();eng.make();total.make();
 }
 void orient(int z,int x,int y,float dx,float dy,float wt){ori[0].add(x,y,dy*dy*wt);ori[1].add(x,y,dx*dx*wt);eng.add(x,y,sqrtf(wt));total.add(x,y,wt);}
 float center(Box b){int a=b.w()/4,c=b.h()/4;return total.sum(b.l+a,b.t+c,b.r-a,b.b-c);}
 float score(Box b,float floor=0){
    if(min(b.w(),b.h())<11 || max(b.w(),b.h())>4.6f*min(b.w(),b.h()))return -1;
    float wt=norm[b.w()+b.h()];float v=val.sum(b)-.71f*center(b);
    if(v*wt<floor)return 0;
    it++;
    auto remove=[&](const vector<Cross>&vec){
        for(auto &z:vec)if(z.x>=b.l&&z.x<b.r&&z.y>=b.t&&z.y<b.b&&used[z.id]!=it){v-=1.25f*z.s;used[z.id]=it;}
    };
    remove(xseg[b.l]);remove(xseg[b.r]);remove(yseg[b.t]);remove(yseg[b.b]);
    return v*wt;
 }
 vector<Cand> all;
 void propose(){
    float floor=0;
    for(float sa=26;sa<=1.19f*sqrt(w*h);sa*=1.29f){
        for(int asp=-3;asp<=3;asp++){
            float f=expf(.21f*asp);
            int a=round(sa*f),b=round(sa/f);
            if(a>1.2f*w||b>1.2f*h)continue;
            a=min(a,w);b=min(b,h);
            int nx=ceilf(4.8f*(w-a)/a),ny=ceilf(4.8f*(h-b)/b);
            for(int i=0;i<=nx;i++)for(int j=0;j<=ny;j++){
                int x=i*(w-a)/max(1,nx),y=j*(h-b)/max(1,ny);
                Box box{x,y,x+a,y+b};
                float s=score(box,floor);
                if(s>floor)all.push_back({box,s});
            }
        }
        if(all.size()>12000){nth_element(all.begin(),all.begin()+9000,all.end());all.resize(9001);floor=all.back().score;}
    }
    sort(all.begin(),all.end());
 }
 void refine(Cand &a){
    // discrete neighboring windows
    for(float ratio:{.125f,.055f}){
        Box prev=a;
        int x=max(2,int(prev.w()*ratio+.5f)),y=max(2,int(prev.h()*ratio+.5f));
        for(int k=0;k<2;k++){
            Box p=a;
            for(int u=-1;u<=1;u++)for(int v=-1;v<=1;v++)if(u||v){
                Box b=k?Box{p.l,max(0,p.t+u*y),p.r,min(h,p.b+v*y)}:Box{max(0,p.l+u*x),p.t,min(w,p.r+v*x),p.b};
                float s=score(b,a.score);
                if(s>a.score)a={b,s};
            }
        }
    }
 }
 bool distinct(vector<Cand>&a,Cand z,float thr){
    for(auto &v:a)if(v.iou(z)>thr)return false;
    return true;
 }
 vector<Cand> get(int maxn){
    propose();vector<Cand> p;
    vector<vector<vector<int>>> cell(w/16+1,vector<vector<int>>(h/16+1));for(auto a:all){
        int x=(a.l+a.r)/32,y=(a.t+a.b)/32;bool ok=true;
        for(int i=max(0,x-a.w()/64-1);i<=min(w/16,x+a.w()/64+1)&&ok;i++)
            for(int j=max(0,y-a.h()/64-1);j<=min(h/16,y+a.h()/64+1)&&ok;j++)
                for(int k:cell[i][j])if(p[k].iou(a)>.69f){ok=false;break;}
        if(!ok)continue;
        cell[x][y].push_back(p.size());
        if(p.size()>=maxn*1.84f)break;
        p.push_back(a);
    }
    // add broad-coverage boxes
    for(float f:{.52f,.72f,1.f})for(float g:{.52f,.72f,1.f}){
        int a=w*f,b=h*g;
        for(int i=0;i<=(a<w?2:0);i++)for(int j=0;j<=(b<h?2:0);j++){
            int x=(w-a)*i/2,y=(h-b)*j/2;
            Box c{x,y,x+a,y+b};p.push_back({c,score(c)});
        }
    }
    for(auto &a:p)refine(a);
    sort(p.begin(),p.end());vector<Cand> out;
    for(auto a:p)if(distinct(out,a,.685f)){
        out.push_back(a);if(out.size()>=maxn-10)break;
    }
    for(float f:{.76f,1.f})for(float g:{.76f,1.f}){
        int a=w*f,b=h*g;
        for(int i=0;i<=(a<w?2:0);i++)for(int j=0;j<=(b<h?2:0);j++){
            int x=(w-a)*i/2,y=(h-b)*j/2;Box c{x,y,x+a,y+b};
            Cand z{c,score(c)};
            if(distinct(out,z,.78f))out.push_back(z);
            if(out.size()==maxn)return out;
        }
    }
    return out;
 }
 int features(Cand a,float* d,float top){
    int x=a.l,y=a.t,u=a.r,v=a.b,dx=u-x,dy=v-y;
    int sz=dx+dy;float s=a.area();float* p=d;
    // shape cues
    float rx=abs(float(x+u)/w-1),ry=abs(float(y+v)/h-1);
    *p++=s;*p++=s/(w*h);*p++=dx;*p++=dy;*p++=float(dx)/dy;
    *p++=min(float(dx)/dy,float(dy)/dx);
    *p++=rx;*p++=ry;*p++=rx*rx+ry*ry;
    *p++=float(y+v)/h;
    *p++=min(x,w-u);*p++=min(y,h-v);*p++=min({x,w-u,y,h-v});
    *p++=(x<3)+(y<3)+(u>w-3)+(v>h-3);
    *p++=a.score;*p++=a.score/top;*p++=av;*p++=sd;
    float en=max(.0001f,total.sum(a));
    *p++=eng.sum(a)/en;*p++=center(a)/en;
    *p++=val.sum(a)/en;*p++=(a.score/norm[sz]+.71f*center(a))/en;*p++=szf(a,en);
    *p++=ori[0].sum(a)/en;
    int cross[2]={};float cm[2]={};
    auto remove=[&](const vector<Cross>&vec,int j){
        for(auto &z:vec)if(z.x>=x&&z.x<u&&z.y>=y&&z.y<v){cross[j]++;cm[j]+=z.s;}
    };
    remove(xseg[x],0);remove(xseg[u],0);remove(yseg[y],1);remove(yseg[v],1);
    for(int i=0;i<2;i++){*p++=cm[i]/en;*p++=cross[i]/(1+sqrt(en));}
    for(int k=0;k<3;k++){
        auto &m=(k? (k==1?total:raw):val);
        float q=max(.0001f,m.sum(a));
        *p++=q/s;*p++=q/sz;*p++=q*norm[sz];*p++=q/(.01f+m.sum(0,0,w,h));
        for(float sc:{.10f,.26f}){
            int i=max(2,int(dx*sc)),j=max(2,int(dy*sc));
            Box b{x+i,y+j,u-i,v-j},c{max(x-i,0),max(y-j,0),min(u+i,w),min(v+j,h)};
            float t=(m.sum(c)-q);float z=(1+t)/(1+max(0,c.area()-a.area()));
            *p++=z;*p++=m.sum(b)/q;*p++=t/q;*p++=z*s/q;
        }
    }
    // oriented edges on each side of box
    float feat[4][8];
    for(int k=0;k<4;k++){
        bool hor=k&1;int l=(hor?dy:dx),s=hor?dx:dy;
        int i=max(3,int(l*.107f)),z=(k<2?1:-1);
        int start=k<2?(hor?y:x):(hor?v:u);
        auto band=[&](int from,int to){
            int r=start+z*from,b=start+z*to;if(z<0)swap(r,b);
            int lim=hor?h:w;r=clamp(r,0,lim);b=clamp(b,0,lim);
            return hor?Box{x,r,u,b}:Box{r,y,b,v};};
        Box b=band(-i,i),c=band(0,i),d=band(-2*i,-i);
        float inside=total.sum(c),both=total.sum(b),aligned=ori[hor].sum(b),outside=total.sum(d);
        float *p=feat[k];
        p[0]=inside/s;p[1]=aligned/s;p[2]=both/en;p[3]=aligned/(both+.1f);
        p[4]=(outside+.1f)/(both+.25f);p[5]=outside/(.1f+en);p[6]=aligned/(.1f+outside+ori[!hor].sum(b));
        p[7]=ori[hor].sum(band(-2,4))/s;
    }
    for(int j=0;j<8;j++){
        float low=1e10f,high=-1e10f,t=0;
        for(int k=0;k<4;k++){float q=feat[k][j];t+=q;low=min(q,low);high=max(q,high);}
        *p++=low;*p++=high;*p++=t;
    }
    // interior contrast and balance
    float left=total.sum(x,y,x+dx/2,v),upper=total.sum(x,y,u,y+dy/2);
    *p++=abs(.5f-left/en);*p++=upper/en;
    left=raw.sum(x,y,x+dx/2,v);upper=raw.sum(x,y,u,y+dy/2);
    *p++=abs(.5f-left/(.001f+raw.sum(a)));*p++=upper/(.001f+raw.sum(a));
    return p-d;
 }
 float szf(Box a,float en){return sz[1].sum(a)/en;}
};
extern "C" int prop(int h,int w,float *e,float* g,int n,int cols,float* out){
    Proposer p(w,h);p.make(e,g);
    auto boxes=p.get(n);
    int i=0;
    for(auto a:boxes){
        out[0]=a.l;out[1]=a.t;out[2]=a.r;out[3]=a.b;out[4]=a.score;
        int cnt=p.features(a,out+5,max(.001f,boxes[0].score));
        if(5+cnt!=cols && i==0)fprintf(stderr,"expected propcols %d\n",cnt+5);
        i++;out+=cols;
    }
    return i;
}
extern "C" int order(int n,float* boxes,float* scores,int maxout,int* inds){
    vector<Box> b(n);vector<float> s(n);vector<float> rel(n,1.f);
    for(int i=0;i<n;i++){
        b[i]=Box{int(boxes[4*i]),int(boxes[4*i+1]),int(boxes[4*i+2]),int(boxes[4*i+3])};
        s[i]=scores[i]*pow(b[i].area(),-.27f)*pow(min(b[i].w(),b[i].h())/sqrtf(b[i].area()),-.17f);
    }
    int m=0;
    for(;m<maxout && m<n;m++){
        int j=-1;float best=0;
        for(int i=0;i<n;i++)if(s[i]*rel[i]>best)best=s[i]*rel[i],j=i;
        if(j<0)break;
        s[j]=0;inds[m]=j;
        for(int i=0;i<n;i++){
            if(s[i]<=0)continue;
            float v=b[j].iou(b[i]);
            if(v>.24f){
                rel[i]=min(rel[i],max(.05f,1.42f-v*1.9f));
                s[i]*=min(1.f,1.23f-.64f*v);
            }
        }
    }
    return m;
}
extern "C" void sup(int n,float *boxes,float *scores,int k,float *out,float nms,float vote,float tau,float decay,int* inds){
    for(int c=0;c<20;c++){
        vector<float> s(n);for(int i=0;i<n;i++)s[i]=scores[i*20+c];
        for(int j=0;j<k;j++,out+=5){
            int top=max_element(s.begin(),s.end())-s.begin();
            if(inds)inds[c*k+j]=top; float a=s[top];out[0]=a;if(a<-1e7)continue;
            float *p=boxes+4*top;float w=0,acc[4]={};
            for(int i=0;i<n;i++){
                float *q=boxes+4*i;
                float dx=min(p[2],q[2])-max(p[0],q[0]),dy=min(p[3],q[3])-max(p[1],q[1]);
                if(dx<=0||dy<=0)continue;
                float t=dx*dy,u=t/((p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-t);
                if(u>=vote){
                    float v=expf(max(-30.f,(s[i]-a)/tau));w+=v;
                    for(int l=0;l<4;l++)acc[l]+=v*q[l];
                }
                if(u>=nms)s[i]=-1.e8f;
                else if(u>.1f)s[i]-=u*decay;
            }
            for(int l=0;l<4;l++)out[l+1]=acc[l]/w;
        }
    }
}
