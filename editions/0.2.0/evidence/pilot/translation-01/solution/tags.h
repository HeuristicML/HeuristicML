#pragma once
#include "common.h"
namespace Tags {
vector<vector<uint8_t>> trainTags,queryTags;
void file(bool save=false){
 FILE*f=fopen("tag.bin",save?"wb":"rb");
 auto handle=[&](auto&seq){int n=seq.size();if(save)dump(f,n);else{load(f,n);seq.resize(n);}for(auto&v:seq)if(save)dump(f,v);else load(f,v);};
 handle(trainTags);handle(queryTags);fclose(f);
}
}
