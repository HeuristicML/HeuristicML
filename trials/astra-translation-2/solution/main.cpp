// German -> English phrase translator. All fitted data structures live
// only for this run. Vocabularies include the inputs but counts, alignments,
// classes, tree labels, etc. come from training bitext only.
#include "smoother.h"
#include "order.h"
#include "align.h"
#include "morph.h"
#include "decoder.h"
#include "rerank.h"

int main(int argc,char**argv){
 cfg.parse(argc,argv);
 load_data();
 init_weights();

 // Weak initial alignment for inducing compound analysis and word families.
 Align::align(false);
 Morph().apply(&Align::priorlinks);
 ty.fit(false,cfg.I("tk",128));
 sx.fit(true,cfg.I("sk",96));
 Align::align(true);
 Align::priorlinks.clear();

 // Predict contextual scores, shared across all hypotheses for an input.
 Orders::order.init();
 Orders::prepare();
 Orders::extended={};
 Orders::order.model={};
 Choice::pred.init();
 lex.build();
 table.fit();
 if(cfg.I("analogy"))Rare::smooth();
 make_lms();
 table.score();
 Decode::Params params;params.init();
 auto r=decode(0,query.size(),params,ntune+nval>0);

 // Free large assets not needed for n-best scoring.
 table={};
 Orders::cost.clear();
 Choice::pred={};
 Rank::run(move(r));
 tick("done");
}
