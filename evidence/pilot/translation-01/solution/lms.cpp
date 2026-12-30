#include "lm.h"
int main(int argc,char**argv){
 readtrain();readclasses();tick("loaded");
 vector<V> val;if(argc>1)tgt.read(val,"/data/dev/reference.en",0);
 #pragma omp parallel for num_threads(2)
 for(int j=0;j<4;j++){
  bool c=j%2==1;LM model;model.train(en,c?6:5,c?&ec:nullptr,j>=2);tick("train");
  model.save(j>=2?(c?"rclm":"rwlm"):(c?"clm":"wlm"));tick("saved");
  if(val.size()){
   double n=0,lp=0;for(auto&v:val){int q=model.start();for(int w:v){if(w>=ec.size()){model.advance(q,UNK);continue;}lp+=model.advance(q,c?ec[w]:w)+(c?eadd[w]:0);n++;}lp+=model.advance(q,EOS);n++;}cerr<<"model "<<j<<" perp "<<exp(-lp/n)<<endl;
  }
 }
}
