#pragma once
#include "context.h"
#include "syntax.h"
// Try to extend a long match, or find a new one via two suffix indices.
struct Match {
    vector<int> m0,m1;
    int length=0,pos=0,pred=0;
    Match(int bits):m0(1<<(bits-2)),m1(1<<(bits-2)){}
    void read(const u8 *s,int i,u64 x,u64 y){
        int &a=m0[mix(x)&(m0.size()-1)];
        int &b=m1[mix(y)&(m1.size()-1)];
        if(length){
            if(pred!=s[i-1])length=0;
            else {pos++;length++;}
        }
        if(length<8){
            auto check=[&](int p){
                if(!p||p==pos)return;
                int l=0;while(l<min(256,p)&&s[p-1-l]==s[i-1-l])++l;
                if(l>length&&l>=3){length=l;pos=p;}
            };
            check(a);check(b);
        }
        if(length)pred=s[pos];
        a=b=i;
    }
    inline int vote(int pre,int j)const{
        int x=(pred+256)>>(7-j);
        return ((x>>1)==pre&&length)?((x&1)?1:-1):0;
    }
};
struct Text {
    Style style;
    Syntax syn;
    u64 w[8]{},classes=0,spans=0,bytes=0,letters=0;
    int len=0,col=0,sep=0;
    void update(int c,int i){
        int t=cls(c);syn.update(c,t,i);style.update(c,t);
        col=c=='\n'?0:col+1;
        bytes=bytes<<8|c;
        if(u64(t)!=(classes&15))spans=spans*16+t;
        classes=classes*16+t;
        if(t<=3||t==6||t==7){
            int l=c>=128?c:c|32;
            w[0]=w[0]*317+l;
            letters=letters*256+l;
            len++;
            if(t!=6)return;
            c=32;
        }
        {
            if(len){
                for(int i=7;i>=1;i--)w[i]=w[i-1];
                len=0;w[0]=0;sep=c;
            }else if(c!=' ')sep=c;
        }
    }
    static constexpr int M=57,O=8;
    Match match;
    Text(int bits):match(bits){}
    void load(const u8 *s,int i,Maps&m,Slot*a){
        if(i)update(alphabet.dec[s[i-1]],i-1);
        int z=0;
        auto put=[&](u64 v){
            u64 k=mix(v+(z+1)*0x9e3779b97f4a7c15ULL);
            a[z++].open(m,k);
        };
        u64 h[9]={};
        for(int j=1;j<=8;j++)h[j]=h[j-1]*613+(i>=j?s[i-j]+1:0);
        for(int j: {0,1,2,3,4,5,6,8})put(h[j]);
        put(bytes>>8&255);
        put(bytes>>16&255);
        put(bytes&0xff00ff);
        put(bytes&0xff0000ff);
        put(bytes&0xffff00ff);
        put(bytes&0xff00ffff);
        put(classes&0xffff);
        put(classes&0xffffffffff);
        put(spans&0xfffffff);
        put(join(bytes&255,classes&0xffffff));
        put(join(bytes&65535,classes&0xffffffff));
        u64 x=w[0],y=join(w[1],x);
        put(x);put(y);
        put(join(w[2],x));
        put(join(x,sep));
        put(join(y,sep));
        put(join(x,classes&0xffffff));
        put(letters&0xffffffff);
        put(letters&0xffffffffffff);
        put(join(bytes&255,min(col,127)));
        put(join(bytes&65535,spans&0xffff));
        put(join(bytes&255,sep));
        syn.emit(s,i,put,bytes,classes,x);
        style.emit(put,bytes,classes,x,syn);
        assert(z==M);
        match.read(s,i,h[4],h[8]);
        for(int j=0;j<M;j++) a[j].read(m);
    }
};
