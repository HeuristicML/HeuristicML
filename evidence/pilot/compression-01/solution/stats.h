#pragma once
#include "gram.h"
#include "lexical.h"
float logistic(float x){return 1.f/(1+expf(-clamp(x,-16.f,16.f)));}
// Reliability cells. Correct odds by the ratio of observed to expected
// counts in an interval. Priors are specified in counts of each outcome.
struct Cal {
  u16 n,k;float expected;
  float correction(float prior)const{
    if(!n)return 1.f;
    float e=max(0.f,min(float(n),expected));
    return ((k+prior)*(n-e+prior))/((n-k+prior)*(e+prior));
  }
  void add(int y,float p){
    ++n;k+=y;expected+=p;
    if(n==32768){n/=2;k=(k+1)/2;expected*=.5f;}
  }
};
struct Model {
  alignas(64) float x[H];
  u16 *id;
  float weight[L]={.35f,.28f,.56f,.39f,.225f,.25f,.22f,.155f,.30f,.28f};
  Cal primary[80];
  static constexpr int J=4;
  Cal corr[1536][40];
  Cal* selected[J],*prim;
  float tilt,tiltp;
  float ref,pr0,pr1,pr2;
  int sgn;

  int pc,dc,wordclass;
  void select(int node,int last,int strength,int kind,int wpos,int hist,int br,int more){
    id=eng.input[eng.n].idx;
    int g=groupFor(node),a=node;
    id[0]=a;
    id[1]=256+last;
    id[2]=512+g*12+strength;
    id[3]=600+kind;
    id[4]=768+wordclass;
    id[5]=1024+br;
    id[6]=1280+more;
    id[7]=1536+g*16;
    id[8]=1664+pc;
    id[9]=1920+dc;

    selected[0]=corr[a];
    selected[1]=corr[256+hist];
    selected[2]=corr[512+g*12+strength];
    selected[3]=corr[640+wpos*6+g];
  }
  // Conditional frequency calibrators.  The centering term in each
  // contingency table is the sum of the corresponding forecasts.
  static constexpr int U=2,R=8,NS=2304;
  Cal tab[U][NS][32];
  Cal* saved[U][R];
  float before[U],after[U];
  int stages;u32 rand=1;
  inline int predict(){
    // Reference strength: magnitude and agreement of categorical evidence.
    __m512 m0=_mm512_setzero_ps(),r=m0,s0=m0;
    for(int i=0;i<80;i+=16){
      __m512 a=_mm512_load_ps(x+i),b=_mm512_abs_ps(a);
      m0=_mm512_max_ps(m0,b);r=_mm512_add_ps(r,a);s0=_mm512_add_ps(s0,b);
    }
    float m=min(9.f,_mm512_reduce_max_ps(m0)),mc=min(9.f,_mm512_mask_reduce_max_ps(2047,_mm512_abs_ps(_mm512_load_ps(x))));
    float z=_mm512_reduce_add_ps(r),s=_mm512_reduce_add_ps(s0);
    float agreement=fabsf(z)/(5+s);
    ref=(.5f*mc+.5f*m)*(.22f+.78f*agreement)+.75f*agreement;
    // For equalized discrimination choose the stratum by a fixed
    // log-opinion pool over suffix, shape and word distributions.
    float ch=.02f*x[0]+.03f*x[1]+.10f*x[2]+.14f*x[3]+.15f*x[4]+.13f*x[5]+.105f*x[6]+.10f*x[7]+.08f*x[8]+.06f*x[9]+.04f*x[10];
    float lex=.11f*x[18]+.10f*x[19]+.23f*x[79]+.045f*x[77]+.055f*x[56]+.045f*x[20];
    float ctx=z*.009f + .025f*(x[11]+x[12]+x[39]+x[46]+x[47]+x[49]);
    float bal=.38f*ch+lex+ctx+.23f*x[64]+.08f*x[83]+.075f*x[85]+.04f*x[89];
    tilt=clamp(bal,-8.f,8.f);
    tiltp=logistic(tilt);
    id[7]+=min(15,int(ref*2));
    __m512 dots=_mm512_setzero_ps();
    for(int i=0;i<D;i+=16){
      __m512 a=_mm512_load_ps(eng.cur.base.f+i);
      #pragma GCC unroll 10
      for(int k=0;k<L;k++)a=_mm512_fmadd_ps(_mm512_load_ps(eng.cur.dev[id[k]].f+i),_mm512_set1_ps(weight[k]),a);
      dots=_mm512_fmadd_ps(a,_mm512_load_ps(x+i),dots);
    }
    float score=tilt+2.5f*_mm512_reduce_add_ps(dots);
    if(!eng.done)score=bal;
    score=clamp(score,-16.f,16.f);
    sgn=score<0;float v=fabsf(score);
    int bin=min(79,int(v*5.f+.5f));
    prim=primary+bin;
    float odds=expf(-v);pr0=odds/(1+odds);
    odds*=prim->correction(6.f);
    pr1=odds/(1+odds);
    int b=min(39,int(v*2.5f+.5f));
    float c=1;
    for(int i=0;i<J;i++){
      selected[i]+=b;
      c*=selected[i]->correction(15.f);
    }
    odds*=sqrtf(sqrtf(c));
    pr2=odds/(1+odds);
    int str=id[2]-512,kind=id[3]-600, node=id[0],g=str/12;
    int match=int(x[64]),wcase=kind/4;
    stages= v>5.5f?0:U;
    int key[U][R]={
      {node,id[1],id[2],id[3],id[4],id[5],id[6],id[7]},
      {16*g+int(clamp(x[0]+8,0.f,15.f)),256+16*g+int(clamp(x[1]+8,0.f,15.f)),512+match*(1-2*sgn)+48+g*64,
       960+16*g+int(clamp(x[79]*(1-2*sgn)+8,0.f,15.f)),1100+wcase*6+g,
       1300+16*g+int(clamp(x[18]+8,0.f,15.f)),1520+g*144+str%12*12+min(11,int(agreement*12)),1430+int(agreement*18)},

    };
    for(int k=0;k<stages;k++){
      int b=min(15,int(v*1.65f+.5f));
      float c=1;
      before[k]=odds/(1+odds);
      for(int j=0;j<R;j++){
        int i=key[k][j];
        if(i<0||i>=NS)i=NS-1;
        Cal *a=saved[k][j]=&tab[k][i][b+((k==1&&(j==2||j==3||j==6||j==7))?0:16*sgn)];
        c*=a->correction(k?38.f:18.f);
      }
      odds*=expf(flog(c)*(k==0?.28f:.35f));
      odds=clamp(odds,1.e-7f,1.e7f);
      after[k]=odds/(1+odds);
    }
    int p=clamp(int((stages?after[U-1]:pr2)*SCALE+.5f),1,int(SCALE-1));
    return sgn?p:SCALE-p;
  }
  void update(int y){
    for(int k=0;k<stages;k++)for(auto a:saved[k])a->add(y==sgn,before[k]);
    prim->add(y==sgn,pr0);
    for(int i=0;i<J;i++)selected[i]->add(y==sgn,pr1);
    // Case-control sampling: downweight observations for which the
    // outcome is already well explained by the fixed reference odds.
    float w=y?1-tiltp:tiltp;
#ifndef NOSAMPLE
    if(eng.done>4096){
       rand=rand*1664525u+1013904223u;
       float keep=.02f+2.60f*w;
       if(keep<1){
         if(float(rand>>8)>keep*16777216.f)return;
         w/=keep;
       }
    }
#endif
    float v=y?1.f:-1.f;
    auto& row=eng.input[eng.n];
    w=sqrtf(w);
    for(int i=0;i<H;i++)row.x[i]=x[i]*w;
    row.y=v*w;
    eng.step();
  }
} model;
