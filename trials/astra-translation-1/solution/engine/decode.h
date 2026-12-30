#pragma once
#include "lm.h"
#include "table.h"
struct Piece { L links; uint16_t a,b,l,r; };
struct Result { Str out; Scores features; vector<Piece> pieces; };
using List=vector<Result>;
struct Settings {
 int beam=156,dist=12,limit=26;
 int k=280,arcs=12;
 float band=18.f;
};
struct Joint;
struct Decoder {
 const Corpus& c;const Table& t;const LM& lm;const ClassLM& clm;
 vector<vector<pair<float,U>>> ranked;
 const Joint* joint=nullptr; const ClassLM* aux=nullptr;
 static void start_thread();
 void select(const Scores& weights,int limit);
 List run(int id,const Scores& weights,const Settings& set)const;
};
