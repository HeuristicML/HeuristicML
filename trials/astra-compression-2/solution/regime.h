#pragma once
#include "contexts.h"
#include "ppm.h"

struct Regime {
    int prev,before;
    u32 classes,syn,wordclass,brackets;
    u32 column;
    int lastPunct,lineHead;
    int match,types,total,depth,ord;
    int b,node,size,stage,which;
    u32 prefix;
    int g,part;
};
