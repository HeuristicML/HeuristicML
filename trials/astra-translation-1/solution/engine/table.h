#pragma once
#include "base.h"
#include "order.h"
#include "context.h"
// e denotes target, f source. All feature logs in nats.
enum Feature {
 LMW, EF, FE, LEXEF, LEXFE,              // LM, phrase and lexical translation
 BM, BS, BD, FM, FS, FD,                 // backward and forward orientation
 DIST, WORD, PHRASE, SINGLE,             // distortion and count penalties
 CLM, INV, BIAS, CTX,                    // class LM, ordering, lexical choice
 EVT, MOVE, JWT, JWU, JCL, JCU,          // bilingual operation LMs
 RLM, CL2, CL3, UNI,                     // extra LM scores
 DEL, INS, MULTI, SAME, LEN, FF, FT,     // word-link and length scores
 RZ, RZ0, CCZ, CCZ0,                     // cloze forest scores
 INNER, FLIP, NOVEL, TLEN,               // additional reordering and LM
 LDW, LDLG, DREP, NF                     // lexical coverage and repetition
};
struct Scores:array<float,NF> {
 float dot(const Scores& x)const{float z=0;for(int i=0;i<NF;i++)z+=(*this)[i]*x[i];return z;}
 Scores& operator+=(const Scores& x){for(int i=0;i<NF;i++)(*this)[i]+=x[i];return *this;}
};
struct Option {
 Scores base={};
 array<float,3> b,f;
 float lm=0,clm=0;
 U len=0,t[MAXPH]={};
 L ali=0;
 L key()const{return hashstr(t,len);}
};
struct Table {
 Orders ord;
 Context ctx;
 Flat<U> idx;
 vector<vector<Option>> dict;
 void build(const Corpus& c,const Bitext& a);
 const vector<Option>& get(L h)const{return dict[idx.get(h)];}
};
