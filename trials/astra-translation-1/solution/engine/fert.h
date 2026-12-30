// This file is included in align.cc inside the alignment namespace.
// Stochastic word-alignment refinement. Each chain resamples discrete word
// links conditional on the other links; jump and fertility histograms are
// updated between sweeps. Chain counts are never shared until averaging.
struct FTables {
 static constexpr int R=13,D=2*R+1,F=6;
 using Jumps=array<float,D>;
 using Fert=array<float,F>;
 int nc;
 const Str& cls;
 vector<Jumps> from,to;
 vector<Fert> fert,fc;
 float jf,ff;
 FTables(const Str& c,bool alt):nc(*max_element(c.begin(),c.end())+1),cls(c),from(nc),to(nc),fert(c.size()),fc(nc),jf(alt?.76f:.63f),ff(alt?.63f:.47f){}
 static int bucket(int d){return R+min(R,max(-R,d));}
 void estimate(const Text& x,const Text& state){
  fill(fert.begin(),fert.end(),Fert());fill(fc.begin(),fc.end(),Fert());
  fill(from.begin(),from.end(),Jumps());fill(to.begin(),to.end(),Jumps());
  Jumps glob={};Fert freq={};
  Str counts;
  for(U l=0;l<state.size();l++){
   auto& s=x[l];counts.assign(s.size()+1,0);
   int p=0;U c=BOS;
   auto step=[&](int i,U k){
    int d=bucket(i-p);
    from[c][d]++;to[k][d]++;glob[d]++;
    p=i;c=k;
   };
   for(U i:state[l])if(i){step(i,cls[s[i-1]]);counts[i]++;}
   step(s.size()+1,EOS);
   for(U i=0;i<s.size();i++){
    int f=min(U(F-1),counts[i+1]);
    fert[s[i]][f]++;fc[cls[s[i]]][f]++;freq[f]++;
   }
  }
  float sum=accumulate(glob.begin(),glob.end(),0.f);
  for(U k=0;k<(U)nc;k++){
   float a=accumulate(from[k].begin(),from[k].end(),0.f);
   float b=accumulate(to[k].begin(),to[k].end(),0.f);
   for(int d=0;d<D;d++){
    float p=(glob[d]+10)/sum;
    float m=p*((d==0||d==D-1)?.095:1)+.0013f;
    from[k][d]=m*powf((from[k][d]+140*p)/((a+140)*p),jf);
    to[k][d]=powf((to[k][d]+140*p)/((b+140)*p),jf);
   }
  }
  float nf=accumulate(freq.begin(),freq.end(),0.f);
  for(auto& v:fc){
   float n=accumulate(v.begin(),v.end(),0.f);
   for(int j=0;j<F;j++)v[j]=.60f*(v[j]+150*freq[j]/nf)/(n+150)+.40f*freq[j]/nf;
  }
  for(U w=4;w<fert.size();w++)if(cls[w]){
   auto& v=fert[w];
   for(int j=0;j<F;j++)v[j]+=12*fc[cls[w]][j]+.10f;
   for(int j=0;j<F-1;j++)v[j]=powf(v[j+1]/v[j],ff);
   v[F-1]=.55;
  }
 }
 void jumps(const Str& s,vector<float>& a)const{
  int n=s.size()+2;a.resize(n*n);
  for(int i=0;i<n-1;i++){
   auto& f=from[i?cls[s[i-1]]:BOS];float* row=a.data()+i*n;
   float z=0;
   for(int j=1;j<n;j++){
    auto& g=to[j==n-1?EOS:cls[s[j-1]]];
    int d=bucket(j-i);z+=row[j]=f[d]*g[d];
   }
   for(int j=1;j<n;j++)row[j]/=z;
  }
 }
};
// Weak pseudo-counts from orthography, agreement of the HMM marginals,
// and sharing of translation evidence between related source forms.
struct Prior {
 vector<float> val,fx,ey;
 Prior(const Corpus& c,const Pairs& pairs,const Posts& hmm,const Morph& morph,bool alt){
  int V=c.str.size();fx.assign(V,.6f);ey=fx;val.resize(pairs.size());
  float sy=alt?.05f:.08f,fm=.7f,alpha=alt?.00032f:.0006f;
  for(U l=0;l<hmm.size();l++){
   auto& m=hmm[l];auto& ids=pairs.idx[l];
   for(U z=0;z<m.size();z++)if(m[z].f*m[z].e>1.e-4f)val[ids[z]]+=m[z].f*m[z].e;
  }
  auto sim=[](const string& a,const string& b){
   int n=0;int len=max(a.size(),b.size());
   while(n<(int)min(a.size(),b.size())&&a[n]==b[n])n++;
   if(n==len)return 1.4f;
   if(n<3||n<len*.45f)return 0.f;
   return .35f*min(1.f,(n/float(len)-.42f)*1.7f)*min(1.f,(n-2)*.33f);
  };
  Flat<float> norm(1<<19);
  for(int i=1;i<V;i++)if(c.fc[i])for(U z=pairs.head[i];z<pairs.head[i+1];z++){
   float p=val[z]/c.fc[i];
   if(p>.04)norm[pairKey(i,pairs.val[z])]=p;
  }
  for(int i=0;i<V;i++)for(U z=pairs.head[i];z<pairs.head[i+1];z++){
   U j=pairs.val[z];
   float v=sy*val[z];
   if(i&&j){
    v+=sim(c.str[i],c.str[j]);
    if(fm&&c.fc[i]<60&&!morph.family.empty()&&c.ec[j]<4000){
     float b=0;
     for(auto [w,p]:morph.family[i])if(p>.1f)b=max(b,p*norm.get(pairKey(w,j)));
     v+=fm*b;
    }
   }
   fx[i]+=v;ey[j]+=v;val[z]=v+alpha;
  }
 }
};
struct Sampler {
 bool rev;
 const Pairs& pairs;const Prior& prior;
 const Text& x;const Text& y;
 Text state;
 vector<float> total,count;
 FTables model;
 U rng;
 vector<unsigned char> votes;
 float random(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return (rng>>8)*(1.f/(1<<24));}
 Sampler(const Corpus& c,const Pairs& p,const Prior& pr,const Posts& post,bool dir,const Str& cls,U seed,bool alt):
  rev(dir),pairs(p),prior(pr),x(rev?c.tgt:c.src),y(rev?c.src:c.tgt),state(x.size()),total(rev?prior.ey:prior.fx),count(prior.val),model(cls,alt),rng(seed){
  size_t cells=0;
  for(U l=0;l<x.size();l++){
   cells+=post[l].size();
   int n=x[l].size(),m=y[l].size();
   for(int j=1;j<=m;j++){
    int best=0,idx=0;float score=-1;
    for(int i=0;i<=n;i++){
     int k=rev?j*(n+1)+i:i*(m+1)+j;
     float z=rev?post[l][k].f:post[l][k].e;
     if(z>score)best=i,idx=k,score=z;
    }
    state[l].push_back(best);
    count[pairs.idx[l][idx]]++;
    total[best?x[l][best-1]:0]++;
   }
  }
  votes.resize(cells);
 }
 void run(int iters,int start,bool alt){
  float pn=alt?.09f:.105f;pn/=1-pn;
  vector<float> jumps,cum;Str word,fert,offs;
  for(int it=0;it<iters;it++){
   model.estimate(x,state);
   size_t base=0;int change=0,nul=0;
   for(U l=0;l<x.size();l++){
    auto& s=state[l];int n=x[l].size(),m=s.size(),stride=n+2;
    auto& ids=pairs.idx[l];
    word.resize(n+1);word[0]=0;copy(x[l].begin(),x[l].end(),word.begin()+1);
    fert.assign(n+1,0);for(U i:s)fert[i]++;
    offs.resize(n+1);cum.resize(n+1);
    model.jumps(x[l],jumps);
    for(int u=0;u<m;u++){
     int j=it&1?m-1-u:u;
     int a=0,b=n+1;
     for(int t=j-1;t>=0;t--)if(s[t]){a=s[t];break;}
     for(int t=j+1;t<m;t++)if(s[t]){b=s[t];break;}
     const float* f=jumps.data()+stride*a;
     const float* g=jumps.data()+b;
     U old=s[j];
     for(int i=0;i<=n;i++)offs[i]=ids[rev?(j+1)*(n+1)+i:i*(m+1)+j+1];
     // Remove the observation. Its new conditional distribution uses
     // the two adjacent nonnull transitions and the fertility change.
     --count[offs[old]];--fert[old];--total[word[old]];
     float z=cum[0]=pn*f[b]*count[offs[0]]/total[0];
     for(int i=1;i<=n;i++){
      float p=count[offs[i]]/total[word[i]];
      float prior=model.fert[word[i]][min(fert[i],U(FTables::F-1))];
      z+=p*prior*f[i]*g[stride*i];cum[i]=z;
     }
     float r=random()*z;int best=0;while(best<n&&cum[best]<r)best++;
     s[j]=best;++count[offs[best]];++fert[best];++total[word[best]];
     change+=old!=U(best);nul+=!best;
     if(it>=start)votes[base+(rev?(j+1)*(n+1)+best:best*(m+1)+j+1)]++;
    }
    base+=ids.size();
   }
   if(omp_get_thread_num()==0&&(it%3==0||it==iters-1))msg()<<"sample "<<it<<" changed "<<change<<", null "<<nul<<"\n";
  }
 }
};
