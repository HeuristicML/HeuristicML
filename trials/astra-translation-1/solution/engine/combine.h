#pragma once
#include "base.h"
struct Translation {
 Str words;
 float score;
};
using KLists=vector<vector<Translation>>;
Text combine(KLists& left,KLists& right,double estimated);
