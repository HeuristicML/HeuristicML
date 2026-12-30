#pragma once
#include "score.h"
struct Trace {
 uint16_t i;
 unsigned char d,rank;
};
struct Hyp {
 V text; Fea f;float score;
 vector<Trace> trace;
};
struct Candidate {
 vector<Hyp> hyps;
 vector<V> samples;
 void write(FILE*g){
   dump(g,int(hyps.size()));
   for(auto&h:hyps){dump(g,h.f);dump(g,h.text);dump(g,h.trace);}
   dump(g,int(samples.size()));for(auto&v:samples)dump(g,v);
 }
 void read(FILE*g){
   int m;load(g,m);hyps.resize(m);
   for(auto&h:hyps){load(g,h.f);load(g,h.text);load(g,h.trace);h.score=h.f.dot(W);}
   load(g,m);samples.resize(m);for(auto&v:samples)load(g,v);
 }
};
