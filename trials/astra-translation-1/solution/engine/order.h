#pragma once
#include "base.h"
using Orders=vector<vector<float>>;
Orders ordering(const Corpus& c,const Bitext& align,const Str& cls);
