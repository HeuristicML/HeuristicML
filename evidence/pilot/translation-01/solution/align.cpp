// Symmetric, smoothed HMM word alignment by EM
#include "family.h"
const int MAX=200,J=25,JJ=2*J+1,K=410;
const int TH=4;
int cls(int f,int w){ if(w==0)return 0;return f>=2300?5+w%200:f>=300?4:f>=50?3:f>=8?2:1; }
struct JModel {
 float cnt[K][JJ];
 void clear(){memset(cnt,0,sizeof(cnt));}
 void fit(JModel *a){
  clear();for(int t=0;t<TH;t++)for(int k=0;k<K;k++)for(int j=0;j<JJ;j++)cnt[k][j]+=a[t].cnt[k][j];
  float all[JJ]={};for(int k=0;k<K;k++)for(int j=0;j<JJ;j++)all[j]+=cnt[k][j];
  float tot=accumulate(all,all+JJ,0.f);
  for(int k=0;k<K;k++){
   float mass=0;for(int j=0;j<JJ;j++){float&c=cnt[k][j];c+= (tot>0? (k==0?60:350)*all[j]/tot : 200*exp(-.72f*abs(j-J-1)))+.05f;mass+=c;}
   for(int j=0;j<JJ;j++){cnt[k][j]=.91f*(cnt[k][j]/mass)+.08f*powf(1+abs(j-J-1),-1.4f)*.20f+.01f/JJ;if(j==0||j==2*J)cnt[k][j]*=.095f;}
  }
 }
};
JModel jf,jr,cjf[TH],cjr[TH];
struct WordPair {float e,f;};
vector<WordPair> p,ct[TH];
struct Pair {int f,e;};
vector<Pair> types;
vector<V> ids;
V is,ie;
vector<uint8_t> sim;
V fg,eg,group;F fe,ee,fgw,egw;
vector<WordPair> clust;
void setupgroup(const Dict&d,V&g,F&add,F&mult){
 Family::learn(d,g);
 V freq(d.size());add.resize(d.size());mult.resize(d.size());
 for(int i=4;i<d.size();i++)freq[g[i]]+=d.freq[i];
 for(int i=4;i<d.size();i++){
   float a=d.freq[i],b=freq[g[i]];
   add[i]=5.f/(b-.86f*a+3.f);
   mult[i]=sqrtf((a+1.f)/(b+1.f));
 }
}
void groupids(const V&st,const vector<V>&rows){
 Family::transitions(src,is,"dec");Family::transitions(tgt,ie,"enc");
 setupgroup(src,fg,fe,fgw);setupgroup(tgt,eg,ee,egw);
 V tmp(tgt.size());vector<V> lists(src.size());group.assign(types.size(),0);
 for(int i=4;i<src.size();i++)lists[fg[i]].push_back(i);
 int gid=0;
 for(auto&ls:lists){V touched;for(int i:ls){int k=st[i];for(int t:rows[i]){
   if(t){int j=eg[t];if(!tmp[j]){tmp[j]=++gid;touched.push_back(j);}group[k]=tmp[j];}k++;
 }}for(int t:touched)tmp[t]=0;}
 clust.resize(gid+1);cerr<<"groups "<<gid<<endl;
}
void sharemass(){
 fill(clust.begin(),clust.end(),WordPair{});
 for(int k=0;k<group.size();k++){
   auto&x=clust[group[k]];x.e+=p[k].e;x.f+=p[k].f;
 }
 #pragma omp parallel for
 for(int k=0;k<group.size();k++)if(group[k]){
   auto [i,j]=types[k];auto&x=p[k];auto a=clust[group[k]];
   float b=.5f*max(0.f,(a.e-x.e)+(a.f-x.f));
   x.e+=b*fe[i]*egw[j];x.f+=b*ee[j]*fgw[i];
 }
}
// index all co-occurring pairs
void prepare(){
 int N=de.size();ids.resize(N);vector<V> lists(src.size());
 long long n=0;for(int i=0;i<N;i++){
  int m=en[i].size()+1;ids[i].resize((de[i].size()+1)*m);n+=ids[i].size();
  int k=0;for(int w:de[i])lists[w].push_back(i*MAX+(++k));
 }
 cerr<<"cells "<<n<<endl;
 vector<V> rows(src.size());
 #pragma omp parallel
 {
 V temp(tgt.size(),-1);
 #pragma omp for schedule(dynamic,20)
 for(int w=1;w<src.size();w++){
  auto& r=rows[w];r.push_back(0);
  for(int x:lists[w]){int i=x/MAX;int*k=ids[i].data()+ (x%MAX)*(en[i].size()+1);*k++=0;for(int t:en[i]){int&y=temp[t];if(y<0){y=r.size();r.push_back(t);}*k++=y;}}
  for(int t:r)temp[t]=-1;
 }
 }
 V st(src.size());for(int i=0;i<tgt.size();i++)types.push_back({0,i});
 for(int i=1;i<src.size();i++){st[i]=types.size();for(int j:rows[i])types.push_back({i,j});}
 #pragma omp parallel for
 for(int i=0;i<N;i++){
  int z=0;for(int t:en[i])ids[i][++z]=t;
  for(int w:de[i])for(int k=0;k<=en[i].size();k++)ids[i][++z]+=st[w];
 }
 cerr<<"types "<<types.size()<<endl;
 int M=types.size();p.resize(M);sim.resize(M);for(auto&v:ct)v.resize(M);
 is.resize(src.size());ie.resize(tgt.size());for(int i=0;i<is.size();i++)is[i]=cls(src.freq[i],i);for(int i=0;i<ie.size();i++)ie[i]=cls(tgt.freq[i],i);
 if(getenv("STEMS"))groupids(st,rows);
 #pragma omp parallel for
 for(int z=0;z<M;z++){
  auto [i,j]=types[z];
  const string&a=src.names[i],&b=tgt.names[j];
  int k=0;float b0=1;
  if(a==b){sim[z]=3;b0=32;}else if(i&&j&&a.size()>=4&&b.size()>=4&&a[0]==b[0]&&a[1]==b[1]){
    while(k<min(a.size(),b.size())&&a[k]==b[k])k++;
    if(k>=4||k>=3&&k>=.60f*max(a.size(),b.size())){sim[z]=k>=.7f*max(a.size(),b.size())?2:1;b0=sim[z]==2?9:4;}
  }
  p[z]={b0,b0};
 }
}
struct Mat {alignas(64) float x[MAX][MAX];};
// rows are emitted words, states are conditioning words. null emits from state i without jumping.
void hmm(int n,int m,const V&s,const V&c,JModel& mod, JModel& count,Mat& h,int iter){
 if(iter<=3){
  float d=iter==0?4:6;
  for(int j=1;j<=m;j++){
   float sum=0;float*row=h.x[j];
   row[0]*=.036f*n;sum=row[0];
   for(int i=1;i<=n;i++){row[i]*=expf(-d*fabsf((j-.5f)/m-(i-.5f)/n));sum+=row[i];}
   float a=1/sum;for(int i=0;i<=n;i++)row[i]*=a;
  }return;
 }
 Mat fw,a,ac;float end[MAX],scale[MAX];int cl[MAX];
 const float nul=.145f;
 for(int k=0;k<=n;k++){
  int l=cl[k]=k==0?0:c[s[k-1]];
  float sum=.00001;
  for(int i=1;i<=n;i++)sum+=(a.x[k][i]=mod.cnt[l][clamp(i-k,-J,J)+J]+.036f/n);
  float r=(1-nul)/(sum*.69f+.31f);
  for(int i=1;i<=n;i++)a.x[k][i]*=r;
  end[k]=.04f/n+.62f*mod.cnt[l][clamp(n+1-k,-J,J)+J]+.20f*expf((k-n)*-.0f-.86f*(n-k));
  fw.x[0][k]=k==0;memset(ac.x[k],0,(n+1)*sizeof(float));
 }
 for(int j=1;j<=m;j++){
  auto cur=fw.x[j],prev=fw.x[j-1],lex=h.x[j];
  memset(cur,0,(n+1)*sizeof(float));
  for(int k=0;k<=n;k++){
   float x=prev[k];auto row=a.x[k];
   for(int i=1;i<=n;i++)cur[i]+=row[i]*x;
  }
  float t=0;for(int i=0;i<=n;i++){cur[i]=cur[i]*lex[i]+prev[i]*nul*lex[0];t+=cur[i];}
  float r=scale[j]=1/t;for(int i=0;i<=n;i++)cur[i]*=r;
 }
 float z=0;for(int i=0;i<=n;i++)z+=end[i]*fw.x[m][i];
 float back[MAX],bb[MAX];for(int i=0;i<=n;i++)back[i]=end[i]/z;
 for(int j=m;j>=1;j--){
  auto lex=h.x[j],prev=fw.x[j-1],cur=fw.x[j];float pn=lex[0]*nul*scale[j];
  float t=0;
  for(int i=0;i<=n;i++){
   bb[i]=back[i]*scale[j]*lex[i];float x=prev[i]*pn*back[i];t+=x;
   lex[i]=max(0.f,cur[i]*back[i]-x);
  }
  lex[0]=t;
  for(int k=0;k<=n;k++){
   float u=back[k]*pn,x=prev[k];auto row=a.x[k];auto ar=ac.x[k];
   for(int i=1;i<=n;i++){float y=bb[i]*row[i];u+=y;ar[i]+=x*y;}
   back[k]=u;
  }
 }
 for(int k=0;k<=n;k++)for(int i=1;i<=n;i++)count.cnt[cl[k]][clamp(i-k,-J,J)+J]+=ac.x[k][i];
}
vector<vector<uint8_t>> out;
void aligner(int idx,int iter,bool last){
 int u=omp_get_thread_num();
 Mat h,b;const V&f=de[idx],&e=en[idx];int n=f.size(),m=e.size();const int*ik=ids[idx].data();
 for(int i=0;i<=n;i++)for(int j=0;j<=m;j++){
   auto pp=p[*ik++];h.x[j][i]=pp.e;b.x[i][j]=pp.f;
 }
 hmm(n,m,f,is,jf,cjf[u],h,iter);hmm(m,n,e,ie,jr,cjr[u],b,iter);
 auto&cnt=ct[u];auto&o=out[idx];if(last)o.resize(n*m*2);ik=ids[idx].data();int q=0;
 for(int i=0;i<=n;i++)for(int j=0;j<=m;j++){
  int id=*ik++;float a=h.x[j][i],d=b.x[i][j];
  if(last){if(i&&j){o[q++]=clamp(int(a*255+.5),0,255);o[q++]=clamp(int(d*255+.5),0,255);}continue;}
  if(i==0){if(j)cnt[id].e+=a;continue;}
  if(j==0){cnt[id].f+=d;continue;}
  float both=a*d;
  if(iter<2){cnt[id].e+=.82f*a+.18f*d+both;cnt[id].f+=.82f*d+.18f*a+both;}
  else {cnt[id].e+=.50f*a+.045f*d+.61f*both;cnt[id].f+=.50f*d+.045f*a+.61f*both;}
 }
}
void fit(int iter){
 int N=types.size();
 float disc=iter==0?.0f:iter<=2?.017f:iter<=4?.035f:.055f;
 #pragma omp parallel for
 for(int i=0;i<N;i++){
  float a=0,b=0;for(auto&v:ct){a+=v[i].e;b+=v[i].f;v[i]={};}
  float prior=group.empty()?(sim[i]==3?.56f:sim[i]==2?.12f:sim[i]?.038f:.00002f):(sim[i]==3?.94f:sim[i]==2?.21f:sim[i]?.050f:.00002f);
  a+=prior;b+=prior;
  p[i]={a*(a+.002f)/(a+disc+.002f),b*(b+.002f)/(b+disc+.002f)};
 }
 if(group.size())sharemass();
 vector<double> den(src.size(),.025),ren(tgt.size(),.025);
 for(int i=0;i<N;i++){auto [x,y]=types[i];den[x]+=p[i].e;ren[y]+=p[i].f;}
 cerr<<" counts null "<<int(den[0])<<" "<<int(ren[0]);
 F pe(den.size()),pf(ren.size());for(int i=0;i<pe.size();i++)pe[i]=1/(den[i]+(i?18.f:0.f));for(int i=0;i<pf.size();i++)pf[i]=1/(ren[i]+(i?18.f:0.f));
 #pragma omp parallel for
 for(int i=0;i<N;i++){
  auto [x,y]=types[i];p[i].e*=pe[x];p[i].f*=pf[y]; if(!x)p[i].e+=.14f*tgt.freq[y]/3275729;if(!y)p[i].f+=.14f*src.freq[x]/3100720;
 }
 if(iter>=4){jf.fit(cjf);jr.fit(cjr);cerr<<" jump1 "<<jf.cnt[1][J+1]<<" "<<jr.cnt[1][J+1];}
 cerr<<endl;
}
int main(int argc,char**argv){
 omp_set_num_threads(TH);readtrain();out.resize(de.size());tick("read");prepare();jf.fit(cjf);jr.fit(cjr);tick("prepared");
 int nit=argc>=2?atoi(argv[1]):10;
 for(int iter=0;iter<=nit;iter++){
  for(auto&j:cjf)j.clear();for(auto&j:cjr)j.clear();
  #pragma omp parallel for schedule(static)
  for(int i=0;i<de.size();i++)aligner(i,iter,iter==nit);
  tick("aligned "+to_string(iter));
  if(iter!=nit)fit(iter);
 }
 FILE*f=fopen("al.bin","wb");for(auto&v:out)dump(f,v);fclose(f);
 tick("done");
}
