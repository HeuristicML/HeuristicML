#pragma once
#include "common.h"
#include "trans.h"

// Character, field, and bracket summaries on the transformed text.
static inline int cls(int c){
    if(c>='a'&&c<='z')return 1;
    if(c>='A'&&c<='Z')return 2;
    if(c>='0'&&c<='9')return 3;
    if(c==' ')return 4;
    if(c=='\n')return 5;
    if(c<32)return 15;
    if(c>=128)return 6+(c>=END);
    if(c=='['||c=='{'||c=='('||c=='<')return 8;
    if(c==']'||c=='}'||c==')'||c=='>')return 9;
    if(c=='\''||c=='"')return 10;
    if(c=='.'||c==','||c==';'||c==':')return 11;
    if(c=='-'||c=='_'||c=='/')return 12;
    if(c=='|')return 13;
    return 14;
}
struct Syntax {
    struct Entry {int kind,p,w,s;} st[64]{};
    int sp=0,quote=0,tick=0,first=0,lines[4]{},words=0;
    int start=0,clen=0;
    u64 dmask=0,mask=0;
    void update(int c,int t,int i){
        if(t==8){
            if(sp<63)st[++sp]={c,i,words,0};
        }else if(t==9){
            int l=c==')'?'(':c==']'?'[':c=='}'?'{':'<';
            for(int j=sp;j;j--)if(st[j].kind==l){sp=j-1;break;}
        }else if(sp&&c=='|')st[sp].s++;
        while(sp&&i-st[sp].p>1024)--sp;
        if(c=='\''){if(++tick==2)quote^=1;}
        else tick=0;
        if(c=='"')quote^=2;
        if(c=='\n'){
            for(int j=3;j;j--)lines[j]=lines[j-1];
            start=lines[0]=i+1;
            quote=first=sp=0;
        }else if(i==start)first=c;
        dmask=(dmask<<8)+(t==3?'0':c);
        mask=(mask<<8)+(t==1?'a':t==3?'0':t==6?6:t==7?7:c);
        if(t<=3||t==6||t==7){
            ++clen;
            if(t!=6)return;
        }
        if(clen){clen=0;words++;}
    }
    int bracket() const{
        return sp?st[sp].kind+128*(sp>1&&st[sp-1].kind==st[sp].kind):0;
    }
    template<class F> void emit(const u8*s,int i,F &put,u64 bytes,u64 classes,u64 x){
        int a=bytes&255,b=bytes&65535,c=bytes&0xffffff;
        int br=bracket();
        int bc=br+256*quote;
        int ar=sp?min(7,words-st[sp].w)+(st[sp].s?8:0):0;
        put(bc*256+a);
        put(join(bc,b));
        put(join(br,c));
        put(join(bc,x));
        put(join(bc*16+ar,classes&0xffffff));
        put(join(br,classes&0xfff));
        put(join(bc*16+ar,b));
        put(join(bc*256+min(255,sp?i-st[sp].p:0),a));
        int col=i-start;
        auto up=[&](int l){
            int j=lines[l]+col;
            return j>=0&&j<i?s[j]:0;
        };
        int prev=up(1);
        put(join(a,first));
        put(join(b,first));
        put(join(first,mask&0xffffffff));
        put(join(classes&0xfffff,min(col,127)));
        put(join(a,prev));
        put(join(prev,up(2)*256+up(3)));
    }
};

// Expand a code into spelling attributes (obtained from the dictionary
// prefix of the stream) for some of the contexts.
struct Style {
    struct Info { int size;u32 suffix; } word{};
    vector<Info> book;
    bool header=true;
    u32 code=0;
    int cap=0;
    u64 lex=0,shape=0,stream=0,syms=0,punc=0,lastcap=0;
    void add(int rank){
        int a=cap*4+min(3,word.size/3);
        int b=rank<128?rank+32:a;
        lex=lex*65536+(word.suffix&65535);
        if(cap)lastcap=word.suffix;
        stream=stream*512+b+256;
        word={0,0};code=0;cap=0;
    }
    void update(int c,int t){
        if(header){
            if(c==10){book.push_back(word);word={0,0};}
            else if(c==0)header=false;
            else {word.size++;word.suffix=word.suffix*256+c;}
            return;
        }
        u32 y=t==1?'a':t==3?'0':c;
        if(t==6)y=code?6:c;
        if(t==7)y=7;
        shape=shape*256+y;
        if((syms&255)!=y)syms=syms*256+y;
        if(t==1||t==3){word.size++;word.suffix=word.suffix*256+c;return;}
        if(t==7){code=c>=MID?code*MANY+(c-MID+1):code*DUAL+c-END+1;return;}
        if(t==6){
            u32 id=code*TERM+c-128;
            if(id<book.size()){word=book[id];add(id);}
            else add(100000);
            return;
        }
        if(word.size)add(100000);
        code=0;
        if(c==' ')return;
        stream=stream*512+c;
        if(c==2||c==3)cap=c-1;
        punc=punc*256+c;
    }
    template<class F> void emit(F&put,u64 bytes,u64 cl,u64 x,const Syntax&syn){
        u64 xp=join(x,cl&15);
        u64 a=bytes&255,b=bytes&65535;
        put(join(xp,lex&0xffff));
        put(join(xp,stream&0x7ffffff));
        put(join(b,shape&0xffffffffffff));
        put(syms&0xffffffffff);
        put(join(b,syms&0xffffffff));
        put(join(a,syn.dmask&0xffffffffff));
        put(join(xp,cap));
        put(join(xp,lastcap));
        int br=syn.bracket()+256*syn.quote;
        int sub=syn.sp?min(4,syn.words-syn.st[syn.sp].w):0;
        put(join(xp,br*4+cap));
        put(join(a,(punc&0xffff)+sub*65536));
        put(join(b,punc&65535));
        put(join(a,(cl&0xfff)*1024+br));
        put(join(a,sub*256+syn.first));
    }
};
