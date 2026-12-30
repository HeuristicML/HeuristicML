#pragma once
#include "common.h"
namespace LexCtx {
struct Sc {float forest=0,near=0,far=0;};
struct Entry {int t;Sc score;};
struct Prediction {
 float pnull=0;
 vector<Entry> vals;
 Sc get(int w)const{for(auto&z:vals)if(z.t==w)return z.score;return {};}
};
vector<vector<Prediction>> result;
void process(bool save){FILE*f=fopen("context.bin",save?"wb":"rb");for(auto&line:result)for(auto&z:line)if(save){dump(f,z.pnull);dump(f,z.vals);}else{load(f,z.pnull);load(f,z.vals);}fclose(f);}
void allocate(const vector<V>&text){result.resize(text.size());for(int i=0;i<text.size();i++)result[i].resize(text[i].size());}
}
