#pragma once
#include "base.h"
constexpr int LABELS=24;
using Prob=array<float,LABELS>;
struct Context {
 vector<vector<Prob>> score;
 Flat<U> id;
 void fit(const Corpus& c,const Bitext& align,const Str& cls);
 bool empty()const{return score.empty();}
 float get(U l,int pos,U s,U t)const{return score[l][pos][id.get(pairKey(s,t))];}
};
