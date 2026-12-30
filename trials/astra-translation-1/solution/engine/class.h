#pragma once
#include "base.h"
// Exchange clustering by bigram mutual information.
Str exchange(const Text& text,const Str& count,int k,int iters=12);
