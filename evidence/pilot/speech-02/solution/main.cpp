/* Single-channel two-voice separation, 8 kHz.
   Signed masks in this program represent source difference, not source 1.
   Before clustering, a frame's positive sign stands for the talker with
   greater clean power around the strongest mixture peak. After clustering
   only the relative signs matter: synthesis uses (mixture +/- difference)/2.

   Collection and inference call the same feature routines. During training,
   a non-null Trainset pointer to a particular stage collects observations
   instead of running its forest. Different stages use different subsets
   of mixtures. Reference spectra, pseudo-labels and orientation against
   reference sources are only used to make training targets.
*/
#include "ens.h"
// Stage-wise training. No test waveforms are opened during fitting.
vector<File> train;
RF* stage[]={&fpitch,&fmask,&ftime,nullptr,&fpair,&fref,&fpol,&freal,&fimag};
const string names="pmtvgrzci";
void collect(Wave &w,int step,Trainset &data,Cov *cv){
 Clip a(w,step==0);
 if(step)a.labels();
 pitches(a,step==0?&data:nullptr);if(!step)return;
 Track track(a);auto y=masks(a,track,step==1?&data:nullptr);if(step==1)return;
 auto b=makeframes(a,y,false);Links L(a,track,b,y,step==2?&data:nullptr,false);if(step==2)return;
 Neighbors D(L,a);Scene s(a,track,b,y,D,stride);
 if(step==3){cv->update(s);return;}
 Graph M=global(s,w.file.index,step==4?&data:nullptr,false);if(step==4)return;
 Estimate o(s,M,D);auto R=refine(a,track,b,y,D,o,step==5?&data:nullptr,false);if(step==5)return;
 auto Y=polish(a,track,b,y,s,M,D,o,R,step==6?&data:nullptr);if(step==6)return;
 fine(a,b,y,o,Y,&data,false,false);
}
void fit(int k,int n,int B,int size,int dep,int nf,int leaf,int off){
 string id=names.substr(k,1);int m=train.size();n=min(n,m);string f=id+".rf";
 pr("Generating %s from %d mixtures, offset %d",id.c_str(),n,off);
 Trainset tr;unique_ptr<Cov[]> cv;if(k==3)cv.reset(new Cov[NTH]);
 #pragma omp parallel for schedule(static,1)
 for(int i=0;i<n;i++){
  Wave w(train[(i+off)%m],true);
  static constexpr int wins[]={340,364,380,392,404,424,440};
  Rng rng(1117+i*161UL+k*10213);Fourier::window(wins[rng.rn(7)]);
  if(k>=3)w.len=min(w.len,45520);
  collect(w,k,tr,k==3?&cv[omp_get_thread_num()]:nullptr);
 }
 if(k==3){
  for(int j=1;j<NTH;j++)cv[0].add(cv[j]);
  model.fit(cv[0]);pr("Speaker metric done");
 }else{
  Matrix matrix(tr);stage[k]->train(matrix,B,size,dep,nf,leaf);stage[k]->compact();
  if(k==7){assert(matrix.y2.size()==matrix.y.size());matrix.y.swap(matrix.y2);fimag.train(matrix,48,252000,18,38,41);fimag.compact();}
 }
}
void learn(){
 train=files("/data/train",147);
 fit(0,143,48,147000,18,17,14,0);
 fit(1,185,48,182000,19,24,16,165);
 fit(2,197,48,181000,19,21,15,360);
 fit(3,845,0,0,0,0,0,0);
 fit(4,554,64,151000,18,25,55,850);
 fit(5,474,64,205000,19,27,28,1410);
 fit(6,450,64,202000,18,26,36,1890);
 fit(7,434,48,238000,19,35,31,2370);
 pr("Training complete");
}
VF predict(Wave &w,int width,int offset=0){
 if(offset){w.x.insert(w.x.begin(),offset,0.f);w.len+=offset;}
 VF a=infer(w,width);
 if(offset){a.erase(a.begin(),a.begin()+offset);w.x.erase(w.x.begin(),w.x.begin()+offset);w.len-=offset;}
 return a;
}
void test(){
 vector<File> test=files(testroot,-1);int n=test.size();pr("Separating %d mixtures",n);
 int done=0;
 #pragma omp parallel for schedule(dynamic,1)
 for(int i=0;i<n;i++){
  Wave w(test[i],false);
  VF a=predict(w,364);
  {
   VF z=predict(w,432,H/2);alignd(w,z,a);
   for(int j=0;j<w.len;j++)a[j]=.5f*(z[j]+a[j]);
  }
  w.save(a);
  #pragma omp critical
  {done++;if(done==10||done%300==0||done==n)pr("Wrote %d/%d",done,n);}
 }
}
int main(){
 omp_set_num_threads(NTH);init();initfine();learn();
 test();
}
