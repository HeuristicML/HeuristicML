#pragma once
#include "table.h"
#include "stats.h"

#include "lexical.h"
#include "classes.h"
#include "layout.h"

struct Match {
   static constexpr int mask=(1<<25)-1;
   u32 *index=zeros<u32>(mask+1);
   int prev=0,len=0;
   int expect=0,dist=0;
   void find(const u8* text,int pos,const u32* h){
     if(!pos){len=0;return;}
     if(len && text[pos-1]==text[prev]){prev++;len++;}else len=0;
     for(int k:{4,9,17}){
       if(pos<k)continue;
       u32 &v=index[mix32(h[k]+k)&mask];int p=v;v=pos;
       if(!p||p>=pos||len>=64)continue;
       int r=0;
       while(r<min(p,96)&&text[p-1-r]==text[pos-1-r])++r;
       if(r>len&&r>=3){len=r;prev=p;}
     }
     expect=text[prev];dist=pos-prev;
   }
   inline int vote(int node)const{int k=tree.branch[0][node][expect];return len&&k?k*2-3:0;}
};
int typeOf(int c){
 if(lower(c))return 1;
 if(upper(c))return 2;
 if(num(c))return 3;
 if(c==' ')return 4;
 if(c==NL)return 5;
 if(c=='-'||c=='\'')return 6;
 if(c==LNK||c==TMPL||c=='['||c=='(')return 7;
 if(c==ENDLNK||c==ENDT||c==']'||c==')')return 8;
 if(c=='.'||c==','||c==':')return 9;
 if(c=='/'||c=='|')return 10;
 if(c>=128)return 11;
 return 12;
}
struct History {
 u32 h[33]{},low[33]{},norm[25]{};
 u32 cls=0,rcls=0,phon=0,mask=0,seq=0;
 int run=0;
 int c=0,d=0,e=0,f=0,g=0,t=0,last=0,sep=0;
 u32 w=0;int wl=0,upperFlag=0;u32 wc=0;
 u32 start=0,first=0,form=0;
 u32 prev[12]{},stem[12]{},prefix[12]{},shape=0,ending=0,anchor=0;
 u32 wsep=0,delims=0,head=0;int count=0;
 int col=0,line=0,above=0,adelta=0;
 int brackets[48]{},offsets[48]{},top=0;
 u32 bracket=0,depth=0,bdist=0;
 int numer=0;u32 beforeNum=0;
 u32 skips[16]{};int lastsep=0;
 int tokenGroup=0;
 void push(int b,int pos){if(top>=47)top=0;brackets[++top]=b;offsets[top]=pos;}
 void close(int b){for(int k=top;k>0;k--)if(brackets[k]==b){top=k-1;break;}}
 void update(const u8 *text,int pos){
   int ch=text[pos];g=f;f=e;e=d;d=c;c=ch;int l=lc(c),ty=typeOf(c);
   if(t==ty)++run;else {run=1;rcls=rcls*16+ty;}
   t=ty;cls=cls*16+ty;phon=phon*8+(letter(c)?1+vowel(c):ty==4?3:num(c)?4:c>=128?5:6);mask=mask*2+isword(c);
   seq=seq*4+(isword(c)?1:c==' '?2:num(c)?3:0);
   for(int i=20;i>0;i--){h[i]=h[i-1]*997+c+1;low[i]=low[i-1]*997+l+1;}
   if(isword(c)||num(c)||isword(d)||num(d)){
     int code=isword(c)||num(c)?l:' ';
     for(int i=12;i>0;i--)norm[i]=norm[i-1]*997+code;
   }
   if(isword(c)){
     if(!wl){lastsep=sep;wsep=delims;delims=0;wc=0;first=c;upperFlag=upper(c);start=0;form=0;}
     if(wl<4)start=start*257+l;
     if(wl<6)form=(form<<2)+ty;
     if(wl&&upper(c))upperFlag|=2;
     ++wl;w=w*261+l;wc=wc*261+c;
   }else{
     if(wl){
       ++count;
       for(int i=11;i>0;i--){prev[i]=prev[i-1];stem[i]=stem[i-1];prefix[i]=prefix[i-1];}
       prev[0]=w;prefix[0]=start;stem[0]=wl<=5?w:norm[3];
       shape=(shape<<6)+min(12,wl)+upperFlag*13;
       ending=ending*257+lc(d);
       if(wl>=5)anchor=w;
       if(count==1)head=w;
       wl=0;w=wc=0;upperFlag=0;
     }
     delims=delims*257+c;sep=num(c)?'0':c;
   }
   if(num(c)){if(!numer)beforeNum=h[1]+257*lc(d)+65537*lc(e);++numer;}
   else numer=0;
   switch(c){
     case NL: line=pos+1;adelta=col+1;col=0;count=head=0;
       if(d==NL)top=0;break;
     case LNK:case TMPL:case '(':case '[':case '{':case '<':case LT:push(c,pos);break;
     case ')':close('(');break;case ENDT:close(TMPL);break;case ENDLNK:close(LNK);break;
     case ']':close('[');break;case '}':close('{');break;
     case '>':close('<');break;case GT:close(LT);break;
     case ITAL:case QUOT:if(brackets[top]==c)close(c);else push(c,pos);break;
   }
   if(c!=NL)++col;
   above=(adelta>col&&line>=adelta?text[pos+1-adelta]:0);
   bracket=brackets[top];bdist=top?min(127,pos-offsets[top]):0;depth=top;
 }
};

constexpr int NC=64;
struct Predict {
 Context ctx[NC];
 float logs[256];
 Predict(){for(int i=0;i<256;i++)logs[i]=flog(i+.3f);}

 Match match;
 Layout lay;History b; Lex lex;int nodeId;
 u32 *occ=zeros<u32>(1<<23);
 int recent=0,recentByte=0,dist=0;
 int n=0;int pos;
 u32 wrong=0;int prevErr=0;
 void key(u32 h,int f=0){ctx[n].prepare(h,n,f);++n;}
 void begin(const u8* text,int p){
   pos=p;n=0;
   const auto& [h,low,norm,cls,rcls,phon,mask,seq,run,c,d,e,f,g,t,last,sep,w,wl,upperFlag,wc,start,first,form,prev,stem,prefix,shape,ending,anchor,wsep,delims,head,count,col,line,above,adelta,brackets,offsets,top,bracket,depth,bdist,numer,beforeNum,skips,lastsep,tokenGroup]=b;
   match.find(text,p,h);
   for(int i:{0,1,2,3,4,5,6,8,10,13,18})key(h[i]);
   // case independent and stripped histories
   for(int i:{2,4,6,9})key(low[i],1);
   for(int i:{4,7,12})key(norm[i],1);
   u32 a=prev[0],a2=prev[1],a3=prev[2];
   u32 q=wl?w*257+1:0;
   u32 z=wl?q:sep+2;
   u32 s=wl?wc:lastsep*0+c;
   key(q,1);key(s);key(comb(a,z),1);key(comb(a2,a,z),1);
   key(comb(a2,z),1);key(comb(a3,z),1);key(comb(a3,a2,a,z),1);
   key(comb(a,s,wl?lastsep:d));key(comb(prefix[0],z),1);key(comb(stem[0],z),1);
   key(comb(syntax.a,z),1);key(comb(syntax.a,syntax.b,z),1);key(comb(shape&63,upperFlag,z));
   key(comb(wl?lastsep:sep,q,upperFlag));key(comb(lay.punct&0xffffff,z,upperFlag));
   key(comb(syntax.typ,bracket,c,upperFlag)); // 33
   key(comb(c,e));key(comb(h[2],f));key(comb(run<8?run:8,h[2],rcls&255));key(comb(syntax.a,a2,q),1);
   key(cls);key(comb(cls&65535,c));key(comb(cls&0xffffff,h[2]));
   key(comb(rcls&65535,z,upperFlag));key(comb(rcls&0xfffff,c));
   key(comb(phon&0xffffff,low[2]),1);key(comb(phon&0777777,lc(c)),1);
   key(comb(seq&0xfffff,h[3]));
   // 46
   key(comb(bracket,c));key(comb(bracket,h[3]));key(comb(bracket,z,upperFlag));
   key(comb(bracket,min(16u,bdist),t));
   if(col<=90&&above)key(comb(col,above,c));else key(comb(lay.marks&65535,t,run,upperFlag));
   if(col<=24)key(comb(col,c,d));else key(comb(lay.leader,min(lay.words,4),c,d));
   if(count<4)key(comb(head,z));else key(comb(t,run,lay.flags&63,bracket));
   key(comb(t,run,c));key(comb(count==0?0:1,t,run,rcls&4095));
   key(comb(wl,upperFlag,c,d));
   key(comb(a,q),1);key(comb(a,a2,q),1);
   key(comb(a2,q,upperFlag));key(comb(syntax.b,a,z),1);
   key(comb(bracket,syntax.a,q,upperFlag));
   key(comb(wl?upperFlag:0,low[2],rcls&4095));
   key(comb(wl?lastsep:c,norm[3]));key(comb(syntax.a,h[2]));
   if(numer||num(d)){
     auto extra=[&](int i,u32 h){ctx[i].prepare(h^0xc6b19ea3,i,0);};
     extra(22,comb(numer,lay.pre));
     extra(23,comb(numer,lay.digits,bracket,lay.leader));
     extra(24,comb(lay.old,numer,lay.digits));
     extra(25,comb(numer,lay.nshort));
     extra(26,comb(numer,lay.line,min(col,96)));
     extra(27,comb(numer,bracket,min(12u,bdist),lay.old));
     extra(28,comb(numer,a,c));
     extra(29,comb(numer,lay.leader,c));
     extra(30,comb(numer,lay.pre&65535,lay.digits));
     extra(31,comb(numer,lay.pre&255));
     extra(32,comb(numer,lay.flags&15,rcls&0xfff));
     extra(33,comb(numer,bracket,c));
     extra(56,comb(numer,lay.marks&65535,c));
     extra(57,comb(numer,lay.nmask));
     extra(58,comb(numer,lay.nshort&0xffffff,lay.digits));
   }else if(c>=128){
     auto other=[&](int i,u32 h){ctx[i].prepare(h^0xa83cd20b,i,0);};
     other(22,lay.utf);other(23,comb(lay.utf&65535,lay.ustart,c));
     other(24,comb(bracket,lay.bytes,c));other(25,comb(lay.bytes,lay.ustart));
     other(26,comb(lay.utf&0xffffff,h[3]));other(27,comb(lay.ustart,c,cls));
     other(28,comb(lay.utf&4095,c,e));other(29,comb(lay.leader,c,d));
   }
   lex.start(text,p,bracket);lex.begin();
   check(n==NC);
   u32& r=occ[mix32(w)&((1<<23)-1)]; recent=wl?r:0;r=p;
   recentByte=text[recent];dist=p-recent;
   for(auto &x:ctx)x.lookup();
   for(int i=0;i<NC;i++)views.setup(i,ctx[i]);
 }
 int point(int node){
   int group=groupFor(node);
   float* x=model.x;
   int ord=0;int idx=node>=DEEP?1:(node>=27&&node<52?2:0);
   auto view=views.view[idx];int offset=idx==0?node:(idx==1?node-DEEP:node-27);
   int node0=node,node1=tree.alias[1][node];
   for(int i=0;i<NC;i++){
     int s=view[i][offset];
     if(s&&i<11)ord=i;
     x[i]=evidence.predict(i,group,s);
     if(i<32)x[96+i]=evidence.det[s];
   }
   int m=match.vote(node);
   int lm=ilog(match.len);
   x[64]=m*float(lm);x[65]=m;x[66]=m*float(min(5,lm));
   x[67]=match.dist<2048?x[64]:0;
   int bb=tree.branch[1][tree.alias[1][node]][recentByte];
   float v=recent&&bb?bb*2-3:0;
   x[68]=v;x[69]=v*max(0.f,5.f-ilog(dist)*.33f);
   lex.predict(node,x+70);nodeId=node;
   static constexpr int order[16]={0,1,2,3,4,5,6,7,11,12,13,15,18,19,20,21};
   for(int i=0;i<16;i++){
      int j=order[i];float v=x[j];
      if(ctx[j].st&&node<64){
        auto c=ctx[j].st->c[ctx[j].fold?node1:node0];
        v=logs[c[1]]-logs[c[0]];
      }
      x[80+i]=v;
   }
   int kind=(min(b.wl,7)*4+b.upperFlag)*4+int(b.bracket?1:0)+2*(b.lastsep==' ');
   int strength=m&&lm>=4?11:ord;
   int freq=ilog(1+ctx[18].e->n);
   model.pc=b.wl?min(freq,6)*24+4*group+(b.upperFlag!=0)*2+(x[72]!=0):168+group*12+int(node>=27&&node<52)*6+min(5,ilog(1+ctx[20].e->n));
   model.dc=group*40+min(4,ilog(1+ctx[min(10,ord)].e->n))*8+(m!=0)+2*(x[79]!=0)+4*(ord>=5);
   model.wordclass=syntax.a;
   model.select(node,b.c,strength,kind,kind,(wrong&31)*6+group,b.bracket,b.cls&255);
   return model.predict();
 }
 void update(int y,int p){
   evidence.update(y);
   lex.step(nodeId,y);model.update(y);int er=(y!=(p>=int(SCALE/2)));wrong=wrong*2+er;
 }
 void done(const u8* text,int p){
   for(auto &x:ctx)x.update(text[p]);
   lex.end(text[p]);
   if(!isword(text[p])&&b.wl)syntax.add(b.w,b.wl,b.upperFlag,b.lastsep,text[p]);
   lay.add(text[p],b.c,!isword(text[p])&&b.wl,b.upperFlag);
   b.update(text,p);
 }
} predictor;
