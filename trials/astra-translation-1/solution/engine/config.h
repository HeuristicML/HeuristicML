#pragma once
#include "table.h"
// Dense hyperparameters in Feature order (table.h). These include length,
// phrase and feature interpolation weights calibrated on the supplied dev
// corpus. During design: upper-envelope sweeps of discrete n-best BLEU, and
// direct ridge solves on within-list feature differences for expected n-gram
// utility, followed by discrete selection of a length offset. No dictionaries,
// word indicators or other corpus-specific parameters are stored here.
namespace weights {
constexpr Scores search={
 .540, .320, .640, .570, .420,
 .380, .260, .350, .580, .030, .250,
 .066, 2.24, .280, -1.56,
 .250, .790, .810, 1.20,
 -1.68, .360, .170, .220, .150, .110,
 0, 0, .220, -.120
};
constexpr Scores forward={
 .3727, .0162, .6329, .3962, .4167,
 .2754, .2585, .2893, .4542, .0183, .1350,
 .0561, 2.0735, .2095, -1.3241,
 .1337, .8058, .8701, .8098,
 -2.521, .5867, .2267, .2046, .1096, .1573,
 .1166, .1577, .2212, -.1665,
 .4526, .5235, .0774, .2983, .0514, .1506, .3386,
 .3239, .3233, .2475, .1024,
 .0969, .2055, -.1739, -.3649,
 .2006, .5863, .1003
};
constexpr Scores backward={
 .3810, .0338, .6078, .3452, .5330,
 .2654, .2226, .2906, .4965, .0890, .2281,
 .0830, 2.1844, .1943, -1.2267,
 .1261, .7173, .7151, .7752,
 -2.4241, .5064, .2403, .1710, .1014, .1746,
 .1204, .1296, .2264, -.0395,
 .4355, .5773, .0990, .3255, .0917, .1839, .3799,
 .3026, .4025, .2776, .1200,
 .2579, .1876, -.1474, -.4248,
 .2764, .5477, .0559
};
}
