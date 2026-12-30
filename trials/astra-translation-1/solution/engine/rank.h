#pragma once
#include "decode.h"
#include "combine.h"
KLists rerank(const Decoder& d,const Bitext& a,const Str& cf,const Str& small,
              const LM& opposite,vector<List>& lists,bool reverse_pass);
