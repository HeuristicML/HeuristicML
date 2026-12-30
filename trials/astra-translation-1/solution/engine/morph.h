#pragma once
#include "base.h"
struct Morph {
 vector<Str> form;
 vector<U> target;
 vector<vector<pair<U,float>>> family;
 void complete(const Corpus& c);
 void learn(const Corpus& c,const Bitext& a);
 void apply(Corpus& c);
};
void refine(const Corpus&,const Morph&,const Str&,const Str&,Posts&,bool);
