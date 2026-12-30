#pragma once
#include "common.h"
namespace Utility {
constexpr int D=100;
using B=unsigned char;
struct Row {
 B x[D]; B label; B order;
 float post;
};
struct ListItem {
 float model,rev,rclass;
 V grams,t;
};
struct List {
 vector<Row> rows;
 vector<ListItem> cands;
 int rlen=0;
 void write(FILE*f){
   dump(f,rlen);dump(f,rows);dump(f,int(cands.size()));
   for(auto&c:cands){dump(f,c.model);dump(f,c.rev);dump(f,c.rclass);dump(f,c.grams);dump(f,c.t);}
 }
 void read(FILE*f){
   load(f,rlen);load(f,rows);int n;load(f,n);cands.resize(n);
   for(auto&c:cands){load(f,c.model);load(f,c.rev);load(f,c.rclass);load(f,c.grams);load(f,c.t);}
 }
};
}
