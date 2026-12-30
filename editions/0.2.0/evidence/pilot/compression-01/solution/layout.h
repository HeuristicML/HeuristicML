#pragma once
#include "base.h"
// Structural signatures: coalesce numeric runs, keep a separate history
// of nonword tokens, and classify UTF-8 lead/continuation bytes.
struct Layout {
  u32 punct=0,marks=0,leader=0,flags=0;
  u32 digits=0,old=0,pre=0,nmask=0,nshort=0,numn=0;
  u32 utf=0,ustart=0,bytes=0;
  int dist=0,words=0,line=0;
  void add(int c,int d,bool endword,int wf){
    if(endword){++words;flags=flags*4+wf;}
    if(c==NL)line=0;
    else if(d==NL)line=c;
    if(!isword(c)){
       if(num(c)){
         if(!num(d)){pre=nmask;++numn;}
         digits=digits*11+(c-47);
       }else{
         if(c!=' '){marks=marks*257+c;dist=0;leader=c;words=0;}
         punct=punct*257+c;
       }
    }
    if(num(d)&&!num(c)){old=digits;digits=0;}
    if(c!=NL&&c!=' ')dist++;
    nmask=nmask*997+(num(c)?'0':lc(c));
    if(!num(d)||!num(c))nshort=nshort*257+(num(c)?'0':lc(c));
    if(c>=192){ustart=c;bytes=1;}
    else if(c>=128)++bytes;else bytes=0;
    utf=16*utf+(c>=240?15:c>=224?14:c>=192?12:c>=128?8:letter(c)?4:c==' '?2:1);
  }
};
