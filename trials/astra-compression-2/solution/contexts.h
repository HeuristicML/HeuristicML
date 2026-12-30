#pragma once
#include "states.h"

inline u64 mix(u64 a,u64 b){return a*0x2d358dccaa6c78a5ull+b;}
inline u64 mix(u64 a,u64 b,u64 c){return mix(mix(a,b),c);}

// Long matches can span many contexts. Continue copying while possible;
// otherwise search several suffix lengths again.
struct Matcher {
    vector<int> pos;
    int mask;
    int length=0,ref=0;
    Matcher(int bits):pos(1<<bits),mask((1<<bits)-1){}
    void begin(const int* text,int i,const u64* h){
        for(int k:{12,6,3,2}){
            int &p=pos[(u32)aval(h[k]+step*k)&mask];
            int prev=p-1;p=i+1;
            if(prev>=2&&length<24&&i>prev){
                int s=0;
                while(s<prev&&s<256&&text[i-1-s]==text[prev-1-s])++s;
                if(s>length){length=s;ref=prev;}
            }
        }
        if(length<2)length=0;
    }
    void end(int c,const int* text){
        if(length&&text[ref]==c){length=min(65535,length+1);++ref;}
        else length=0;
    }
};

struct Text {
    u64 h[13]{};
    u64 classes=0,types=0,groups=0,freqs=0;
    u64 syn=0,wordClass=0;
    u64 word[9]{};
    int wlen=0;
    u32 lengths=0;
    u64 delimiters=0;
    int lastPunct=0,fromPunct=0;
    u32 brackets=0;
    int column=0;
    int prevStart=-1,line=0;
    int lineHead=0;
    int which=0;
    u64 content=0;
    u32 front=0,back=0;
    int previous=0;
    u32 cases=0;
    int age=0,bar=0,quotation=0;
    u64 bin=0;
    int lineType=0;
    
    int digits=0,lead=0;
    u64 shortPattern=0;
    u32 slot=0;
    void commit(u64 id,int n){
        lengths=(lengths<<4)+min(15,n);
        for(int i=8;i>1;--i)word[i]=word[i-1];
        word[1]=id;
        if(id>=Dic+64)content=id;
        word[0]=0;wlen=0;
    }
    void update(int c,int index,const Alphabet::Token &s){
        for(int i=12;i>0;--i)h[i]=mix(h[i-1],c+1);
        ++fromPunct;
        ++age;
        if(c=='['||c=='('||c=='{'||c=='<'){
            age=0;bar=0;
        }
        if(c=='|'||c==':')bar=c;
        if(c=='"'||c=='\'')quotation^=c;
        if(c=='\n'){quotation=bar=0;lineType=0;}
        if(!lineType&&c!=' '&&c!='\n')lineType=c;
        if(digit(c)){
            if(!digits)lead=previous;
            ++digits;
        }else digits=0;
        ++column;
        if(alpha(c)){
            ++wlen;word[0]=word[0]*263+small(c);
            which=1;
        }else{
            if(wlen)commit(word[0]+(1ull<<32),wlen);
            if(c>=Dic){
                commit(c,s.nchar);which=2;
                front=s.front;back=s.back;
            }else{
                delimiters=(delimiters<<9)+c;
                if(c!=' '&&!digit(c)&&c<Cap)lastPunct=c,fromPunct=0;
                if(c=='['||c=='<'||c=='('||c=='{')brackets=(brackets<<8)+c;
                if(c==']'||c=='>'||c==')'||c=='}')brackets>>=8;
                if(c=='\n'){
                    lineHead=0;column=0;prevStart=line;line=index+1;brackets=0;
                }
                which=c>=Cap?3:digit(c)?4:0;
            }
        }
        if(column==1)lineHead=c;
        int tag=c>=Dic?s.group:(c>=128&&c<Cap?shape(c)+128:c%120+135);
        syn=syn*256+(tag%256);
        if(c>=Dic)wordClass=wordClass*256+(tag%256);
        int t=s.type;
        if(c>=Dic){
            int cap=previous==Cap||previous==Caps;
            cases=(cases<<2)+cap+int(previous==Caps);
        }
        previous=c;
        slot= (brackets&255)+256*(brackets?min(7,age)+8*int(bar!=0):16*int(quotation!=0));
        int code=c<Dic?c:c<Dic+100?c:380+s.group;
        bin=bin*512+code;
        shortPattern=(shortPattern<<6)+(c>=Dic?32+4*min(7,logBucket(c-Dic)/2)+(cases&3):c%32);
        if(int(types&15)!=t)types=(types<<4)+t;
        classes=(classes<<4)+t;
        int r=c>=Dic?min(7,logBucket(c-Dic)/2):8+t%8;
        freqs=(freqs<<4)+r;
        groups=(groups<<2)+int(t==0||t==3?0:t==1||t==2||t>=13?1:t==4?2:3);
    }
    template<class Add>
    void make(const int* p,Add add){
        int a=p[-1],b=p[-2],c=p[-3],d=p[-4];
        auto cls=[&](int n){return classes&((1ull<<(4*n))-1);};
        auto *w=word;
        u64 start=w[0];
        // adjacent and gapped token models
        for(int i:{0,1,2,3,4,5,6,7})add(h[i]);
        add(h[10]);add(mix(slot,cls(2)));add(mix(slot,a));add(mix(quotation,cls(3)));
        add(b);add(mix(a,c));add(mix(b,c));add(mix(a,d));
        add(mix(c,syn&65535));
        add(mix(a,(syn>>8)&255));
        // word shape and class models
        add(cls(1));add(cls(2));add(freqs&65535);
        add(cls(4));add(cls(8));add(types&0xffffff);
        add(mix(cls(4),a));
        add(shortPattern&0xffffff);
        add(mix(cls(6),h[2]));
        add(mix(bin&0x7ffffff,cases&15));
        add(syn&255);add(syn&65535);
        // word prefix with preceding words and punctuation in various combinations
        u64 pair=mix(start,w[1]);
        add(start);add(pair);add(mix(pair,w[2]));
        add(mix(start,w[2]));add(mix(start,w[3]));add(mix(start,w[4]));
        add(syn&0xffffff);add(mix(w[1],a));
        add(mix(w[2],a));add(mix(b,cls(1)));
        add(syn&0xffffffff);
        add(mix(cases&255,wordClass&65535,cls(2)));
        add(mix(delimiters&511,start));add(mix(delimiters&0x7ffffff,a));
        add(mix(content,start));add(wordClass&65535);
        add(mix(back&65535,cls(2)));add(mix(back&0xffffff,a<Dic?a:0));
        add(mix(w[1],wordClass&0xffffff,cls(2)));
        add(mix(b,syn&255));
        // line, bracket, field and delimiter contexts
        int idx=prevStart+column;
        int above=prevStart>=0&&idx<line?p[idx-line-column]:-1;
        int col=min(column,1023),punc=lastPunct+256*min(16,logBucket(fromPunct));
        add(mix(brackets&255,h[1]));add(mix(brackets&65535,h[2]));
        add(mix(brackets&255,cls(3)));add(mix(punc,a));
        add(mix(lineType,mix(cls(2),brackets&255)));
        add(mix(col,a));add(mix(above,a));
        add(mix((lineHead==lineType?col:logBucket(col)),cls(2)));
        add(mix(lineHead,h[1]));add(mix(lineHead,h[2]));
        add(mix(lineHead,cls(3)));
        add(mix(digits?lead:bar,cls(4),digits?a:h[1]));
        add(mix(a,syn&0xffffff));
        add(mix(cls(3),lastPunct,brackets&255));
    }
};

// Cache predictors at several time scales
struct Recent {
    int time;
    float total[2];
    float shortc[2];
    float longc[2];
    void update(int y){++total[y];++shortc[y];++longc[y];}
};
