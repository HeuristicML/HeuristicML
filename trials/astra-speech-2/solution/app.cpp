/* Two-speaker separation via local harmonic attribution and speaker contrast

   Fit order is given in run.sh. No utterance identification is necessary:
   in one frame the source dominant at the largest sinusoidal peak is the
   "anchor". Work in these local coordinates, then infer the global signs
   of the anchors. The regression and reconstruction targets use difference
   signals: the output pair always has the mixture as its sum.

   pitch.h, sig.h       Estimate harmonic order by supervised harmonic sieve.
   local.h, pair.h      Group peaks near an anchor, taking account of the
                        time-course of their frequency and amplitude.
   voice.h, metric.py   Acoustic and phase attributes of local glimpses;
                        discriminants via eigenproblems and direct regression.
   continuity.h,        Estimate time continuity, contrast the speakers and
   global.h             use pairwise same-orientation estimates for a signed
                        spectral partition of frames.
   tone.h, dynamic.h    Track both F0s including ambiguity in orientation.
   harmonic.h,          Measure coherent components by chirp projection
   tracking.h           and complex time-coupled least squares.
   mask.h               Regress a phase-sensitive mask for each peak.
   bin.h,               Estimate complex TF-bin masks from measurements
   harmonic_prior.h     including phase structure and an initial separation.
   adaptive.h           Synthesis filter bank and waveform calibration.
   rf.h                 Subsampled regression forests used throughout.
*/
#include "base.h"
#include "adaptive.h"
static Calibration calibration;
static RF rfLocal,rfGlobal,rfTone,rfMask,rfReal,rfImag,rfC;
static Basis basis;
static void load(const string&arg){
 if(arg=="pitch")return;
 loadPitch();if(arg=="local")return;
 rfLocal.load("local.rf");if(arg=="metric"||arg=="tone")return;
 basis.load();if(arg=="cont")return;
 rfC.load("cont.rf");if(arg=="global")return;
 rfGlobal.load("global.rf");rfTone.load("tone.rf");atoms.init();
 if(arg=="mask")return;
 rfMask.load("mask.rf");bin_init();
 if(arg=="bin")return;
 rfReal.load("real.rf");rfImag.load("imag.rf");
 if(arg=="cal")return;
 calibration.size=96;
 if(!ifstream("fit.cal",ios::binary).read((char*)calibration.coeff,calibration.size*4))abort();
}
static vector<float> metric_rows(int i,Mix&m,Local&l){
 auto vv=makeviews(m,l);int width=vv[0].acoustic(m.frames[0]).n+8;
 vector<float> out(m.T*width);
 for(int j=0;j<m.T;j++){
  auto &v=vv[j];auto q=l.anchor[j];
  float *x=&out[j*width];x[0]=i;x[2]=q?q->target:0;x[3]=q?q->amp:0;
  auto z=v.acoustic(m.frames[j]);memcpy(x+8,z.x,z.n*4);
 }
 return out;
}

static vector<float> stretch(const vector<float>&x,int n){
 vector<float> out(n);double step=double(x.size())/n;float cf=min(1.,1/step);
 constexpr int A=13;static constexpr int up=1000;
 vector<float> w(up*A+2);
 for(int i=0;i<=A*up;i++){
  float t=float(i)/up;
  w[i]=i==0?cf:(sinf(pi*t*cf)/(pi*t))*(.5f+.5f*cosf(pi*t/A));
 }
 for(int i=0;i<n;i++){
  double t=i*step;int c=int(t);int u=ir((t-c)*up);float p=0;
  for(int j=max(0,c-A+1);j<=min(c+A,(int)x.size()-1);j++)p+=x[j]*w[abs((j-c)*up-u)];
  out[i]=p;
 }
 return out;
}
static void learn(string arg){
 int n=opt("NTRAIN",300),off=opt("OFFSET",0),samp=opt("SAMPLES",360);
 auto files=trainset(n,off); n=files.size();
 Data d;vector<float> yi;ofstream fp;if(arg=="metric")fp.open("tr.bin",ios::binary);if(arg=="cal")fp.open("gramt",ios::binary);
 #pragma omp parallel for ordered schedule(dynamic,1)
 for(int i=0;i<n;i++){
  auto &[dir,name]=files[i];RNG rng(512001+i);
  Mix m;
  m.x=readwav(dir+"/input/"+name);m.s1=readwav(dir+"/s1/"+name);m.s2=readwav(dir+"/s2/"+name);
  // Random excerpts approximate the range of recording lengths in development.
  int t=m.x.size();int len=t;
  if(arg=="mask"||arg=="global"||arg=="bin"||arg=="cal")len=min(len,24000+int(rng()%45000));
  if(len<t){
   int pos=rng()%(t-len+1);
   for(auto a:{&m.x,&m.s1,&m.s2}){a->erase(a->begin(),a->begin()+pos);a->resize(len);}
  }
  if(uni(rng)<.24f){
   int outlen=ir((1.03f+uni(rng)*.093f)*len);
   for(auto a:{&m.x,&m.s1,&m.s2})*a=stretch(*a,outlen);
  }
  m.analyze(true,arg=="pitch");
  Data sample;vector<float> rows,y;vector<double> gram;
  if(arg=="pitch") sample=pitch_train(m,rng,samp);
  else{
   Local l;analyze_pitch(m,rfPitch);
   if(arg=="local")l.analyze(m,rfLocal,&sample,&rng,samp);
   else{
    l.analyze(m,rfLocal);
    if(arg=="metric")rows=metric_rows(i,m,l);
    else if(arg=="tone")sample=sampletones(m,l,rng,samp);
    else{
     Orient o;o.init(m,l,basis,arg=="cont"?nullptr:&rfC);
     if(arg=="cont")o.cont.init(o,l,rfC,&sample,&rng,samp);
     else if(arg=="global")sample=o.sample(l,rng,samp);
     else{
      Pairset p;p.build(o,l,rfGlobal);vector<float>x;float ev=p.solve(o,x);
      MaskFeatures mf(m,l,o,x,ev);mf.refine(rfTone);
      if(arg=="mask")sample=mf.train(rng,samp);
      else{
       mf.predict(m,rfMask,1.065f);BinModel b(m,mf.notes,ev,move(mf.tracked));
       if(arg=="bin")b.sample(sample,y,rng,samp);
       else gram=Calibration::gram(b,b.predict(&rfReal,&rfImag));
      }
     }
    }
   }
  }
  #pragma omp ordered
  {
   if(arg=="metric")fp.write((char*)rows.data(),rows.size()*4);
   else if(arg=="cal")fp.write((char*)gram.data(),gram.size()*8);
   else d.append(sample);
   if(arg=="bin")yi.insert(yi.end(),y.begin(),y.end());
   if((i+1)%200==0||i+1==n)fprintf(stderr,"%.1f sampled %d/%d, rows %d\n",sec(),i+1,n,d.size());
  }
 }
 if(arg=="metric"||arg=="cal"){if(!fp)abort();return;}
 RF rf;rf.fit(d,opt("NT",32),opt("SUB",300000),opt("MT",9),opt("LEAF",60),opt("DEPTH",18));
 if(arg=="bin"){
  rf.save("real.rf");d.y.swap(yi);d.z.swap(d.zi);RF ir;ir.fit(d,opt("NI",26),opt("SUB",340000),opt("MT",14),opt("LI",170));ir.save("imag.rf");
 }else rf.save(arg+".rf");
}
struct Estimate {vector<float> diff;float confidence;};
static Estimate separate(vector<float> data){
  Mix m;m.x=move(data);m.analyze(false,false);
  analyze_pitch(m,rfPitch);Local l;l.analyze(m,rfLocal);
  Orient o;o.init(m,l,basis,&rfC);Pairset p;p.build(o,l,rfGlobal);vector<float>x;
  float ev=p.solve(o,x);
  MaskFeatures mf(m,l,o,x,ev);mf.refine(rfTone);
  mf.predict(m,rfMask,1.065f);
  BinModel b(m,mf.notes,ev,move(mf.tracked));auto coeff=b.predict(&rfReal,&rfImag);
  auto y=calibration.apply(b,coeff);
  for(size_t j=0;j<y.size();j++)y[j]=2*y[j]-m.x[j];
  return {move(y),ev};
}
// Different placements of STFT bins and analysis windows relative to
// harmonics. Combine estimates after within-recording permutation alignment.
static vector<float> ensemble(const vector<float>&x){
  int len=x.size();
  auto a=separate(x);
  auto b=separate(stretch(x,ir(len*1.102f)));
  // A third view, also changing absolute polarity. Both waveforms of this
  // estimate must of course be changed back to the original polarity.
  auto inv=stretch(x,ir(len*1.14f));
  for(auto &q:inv)q=-q;
  auto c=separate(move(inv));
  auto v=stretch(b.diff,len),w=stretch(c.diff,len);
  for(auto&q:w)q=-q;

  // Project out the common mixture direction before comparing partitions.
  double e=1.e-9,xa=0,xb=0,xc=0,ab=0,ac=0,bc=0;
  for(int i=0;i<len;i++){
   e+=x[i]*x[i];xa+=x[i]*a.diff[i];xb+=x[i]*v[i];xc+=x[i]*w[i];
   ab+=a.diff[i]*v[i];ac+=a.diff[i]*w[i];bc+=v[i]*w[i];
  }
  ab-=xa*xb/e; ac-=xa*xc/e; bc-=xb*xc/e;
  int signB=1,signC=1;
  double best=-1.e100;
  for(int s:{1,-1})for(int t:{1,-1}){
   double fit=s*ab+t*ac+s*t*bc;
   if(fit>best){best=fit;signB=s;signC=t;}
  }
  float wa=clip(.47f+3.1f*(a.confidence-b.confidence),.16f,.84f);
  float wc=clip(.336f+2.2f*(c.confidence-.5f*(a.confidence+b.confidence)),.06f,.65f);
  for(int i=0;i<len;i++){
   float diff=(1-wc)*(wa*a.diff[i]+(1-wa)*signB*v[i])+wc*signC*w[i];
   a.diff[i]=.5f*(x[i]+diff);
  }
  return move(a.diff);
}
static void inference(bool eval){
 auto files=getfiles(env("TEST_DIR",eval?"/data/dev":"/data/test"),eval?opt("NEVAL",120):-1,eval?opt("ESTART",0):0);
 Stats stats;int n=files.size();vector<double> metric(n);int cnt=0;
 #pragma omp parallel for schedule(dynamic,1)
 for(int i=0;i<n;i++){
  auto &[dir,name]=files[i];Mix m;m.x=readwav(dir+"/input/"+name);
  auto y=ensemble(m.x);vector<float>z(y.size());
  for(size_t j=0;j<y.size();j++){
   uint32_t raw;memcpy(&raw,&y[j],4);
   if((raw&0x7fffffff)>=0x7f800000)y[j]=.5f*m.x[j];
   z[j]=m.x[j]-y[j];
  }
  if(eval){
   m.s1=readwav(dir+"/s1/"+name);m.s2=readwav(dir+"/s2/"+name);
   metric[i]=eval_sources(m,y,z);
  }else do_write(name,y,z);
  #pragma omp critical
  {
   cnt++;if(cnt%200==0||cnt==n)fprintf(stderr,"%.1f inferred %d/%d\n",sec(),cnt,n);
  }
 }
 if(eval){stats.items=metric;stats.show("SI-SDRi");}
}
int main(int argc,char**argv){
 if(argc<2)return 1;
 initfft();string arg=argv[1];load(arg);
 if(arg=="run"||arg=="eval")inference(arg=="eval");else learn(arg);
 return 0;
}
