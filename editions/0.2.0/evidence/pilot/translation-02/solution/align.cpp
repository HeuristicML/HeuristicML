#include "base.h"
// directional HMM with explicit start and end, null emissions independent of position
const int L=240;
struct Lex{float a,b;};
const float nullmix=.145f;
struct Jump{
 float p[L*2+1];
 void init(){for(int k=-L;k<=L;k++)p[L+k]=.012/(1+abs(k)/10.)+exp(-.78*abs(k-1))*(k==0?.45:1.);}
 void update(double* c){
  double m=accumulate(c,c+2*L+1,0.);
  for(int k=-L;k<=L;k++)p[L+k]=(c[k+L]+.001*m/(2+abs(k)))/m;
 }
};
struct Work{
 alignas(64) float tr[L][L], alpha[L][L],pr[L][L], beta[L],old[L],q[L][L],sc[L];
 float hmm(const VI&x,const VI&y,float nulls[],Jump &jp, double *dc,float *nc,float post[][L],int iter){
  const int n=x.size(),m=y.size(); float ll=0;
  if(iter<4){
   for(int i=0;i<m;i++){
    float nu=nulls[y[i]]*nullmix*n;float norm=nu;
    for(int j=0;j<n;j++){
     float dis=fabsf((j+.5f)/n-(i+.5f)/m);
     float f=expf(-5*dis)*2.9f;
     norm+=(post[i][j]=q[i][j]*f);
    }
    float r=1.f/norm;ll+=logf(norm/n);
    nc[y[i]]+=nu*r;for(int j=0;j<n;j++)post[i][j]*=r;
   }
   return ll;
  }
  for(int j=0;j<=n;j++){
   float z=0;
   for(int k=0;k<=n;k++)z+=jp.p[L+k+1-j];
   float f=(1-nullmix)/z;
   for(int k=0;k<=n;k++)tr[j][k]=jp.p[L+k+1-j]*f;
  }
  // alpha[i][j] probability of ending up at word j (0=BOS) having generated i words.
  fill_n(alpha[0],n+1,0);alpha[0][0]=1;
  for(int i=0;i<m;i++){
   float *prev=alpha[i],*cur=alpha[i+1];
   fill_n(pr[i],n,0);
   for(int j=0;j<=n;j++){
    float a=prev[j];
    for(int k=0;k<n;k++)pr[i][k]+=a*tr[j][k];
   }
   float nu=nullmix*nulls[y[i]],z=nu;
   cur[0]=nu*prev[0];
   for(int k=0;k<n;k++){
    float v=pr[i][k]*q[i][k];
    z+=v;cur[k+1]=nu*prev[k+1]+v;
   }
   sc[i]=1/z;ll+=logf(z);
   for(int k=0;k<=n;k++)cur[k]*=sc[i];
  }
  float z=0;
  for(int j=0;j<=n;j++)z+=alpha[m][j]*tr[j][n];
  for(int j=0;j<=n;j++)beta[j]=tr[j][n]/z;
  float buf[L];
  for(int i=m-1;i>=0;i--){
   for(int k=0;k<n;k++){
    buf[k]=q[i][k]*sc[i]*beta[k+1];
    post[i][k]=pr[i][k]*buf[k];
   }
   float nu=nullmix*nulls[y[i]]*sc[i],nn=0;
   // accumulate transition counts using a sample of the observations
   bool estimate=(y[i]%5==iter%5);
   float acc[2*L+1];if(estimate)fill(acc+L-n,acc+L+n+1,0.f);
   for(int j=0;j<=n;j++){
    float z=0;
    if(estimate){
     for(int k=0;k<n;k++){float r=tr[j][k]*buf[k];z+=r;acc[L+k+1-j]+=alpha[i][j]*r;}
    }else{
     for(int k=0;k<n;k++)z+=tr[j][k]*buf[k];
    }
    nn+=alpha[i][j]*nu*beta[j];old[j]=nu*beta[j]+z;
   }
   nc[y[i]]+=nn;
   if(estimate)for(int k=L-n;k<=L+n;k++)dc[k]+=acc[k];
   copy_n(old,n+1,beta);
  }
  return ll;
 }
};
struct Mat{
 float a[L][L],b[L][L];
 void write(const VI&x,const VI&y,string&str){
  int n=x.size(),m=y.size();
  bool links[L][L]{}; int hx[L]{},hy[L]{};
  auto link=[&](int i,int j){links[i][j]=1;hx[j]++;hy[i]++;};
  for(int i=0;i<m;i++)for(int j=0;j<n;j++){
   float p=a[i][j],q=b[j][i];if(p*q>=.21||p+q>1.12)link(i,j);
  }
  // grow neighbours with good evidence in one of the directions
  for(int pass=0;pass<3;pass++)for(int i=0;i<m;i++)for(int j=0;j<n;j++)if(!links[i][j]&&(!hx[j]||!hy[i])){
   float p=a[i][j],q=b[j][i];
   bool near=false;
   if(p+q<.42)continue;
   for(int r=max(0,i-1);r<=min(i+1,m-1);r++)for(int s=max(0,j-1);s<=min(j+1,n-1);s++)near|=links[r][s];
   bool alone=!hx[j]&&!hy[i];
   if(pass<2&&near&&(alone||p+q>=.59))link(i,j);
   else if(pass==2&&alone&&p+q>.50)link(i,j);
  }
  for(int j=0;j<n;j++)for(int i=0;i<m;i++)if(links[i][j])str+=to_string(j)+"-"+to_string(i)+" ";
 }
};
int main(){
 Vocab de,en;VV x=de.load("train.d",true),y=en.load(enfile,true);int N=x.size();
 VV offsets(N);vector<vector<pair<int,int>>>f(de.n());
 for(int s=0;s<N;s++){
  if(x[s].size()>L-2||y[s].size()>L-2||x[s].empty()||y[s].empty()){x[s].clear();y[s].clear();continue;}
  offsets[s].resize(x[s].size()*y[s].size());
  for(int j=0;j<(int)x[s].size();j++)f[x[s][j]].emplace_back(s,j);
 }
 // sparse translation matrices, one common index for each word pair
 VI start(de.n()+1),id(en.n(),-1),tgt;tgt.reserve(20000000);
 for(int a=0;a<de.n();a++){
  start[a]=tgt.size();
  for(auto [s,j]:f[a]){
   int *p=&offsets[s][j*y[s].size()];
   for(int b:y[s]){
    if(id[b]<start[a]){id[b]=tgt.size();tgt.push_back(b);}
    *p++=id[b];
   }
  }
 }
 int K=tgt.size();start.back()=K;
 vector<Lex> l(K);vector<float>prior(K);
 msg("pairs",K,"src/tgt",de.n(),en.n());
 VI ad(de.n()),bd(en.n()),adcount(de.n()),bdcount(en.n());
 vector<VI>ac(de.n());ifstream adin("de.grp"),bdin("en.grp");
 for(int i=0;i<de.n();i++){adin>>ad[i];adcount[ad[i]]+=de.cnt[i];ac[ad[i]].push_back(i);}
 for(int j=0;j<en.n();j++){bdin>>bd[j];bdcount[bd[j]]+=en.cnt[j];}
 VI grp(K),pos(en.n(),-1);int size=0;
 for(auto&v:ac){int offset=size;
  for(int a:v)for(int k=start[a];k<start[a+1];k++){
   int &p=pos[bd[tgt[k]]];if(p<offset)p=size++;grp[k]=p;
  }
 }
 msg("groups",size);
 vector<float> nfa(en.n(),1),nfb(de.n(),1);
 // orthographic similarity prior
 #pragma omp parallel for schedule(dynamic,10)
 for(int a=0;a<de.n();a++)for(int k=start[a];k<start[a+1];k++){
  int b=tgt[k]; auto &u=de.word[a],&v=en.word[b];float h=0;
  if(u==v)h=.65;
  else if(min(u.size(),v.size())>=4){
   int mx=max(u.size(),v.size()),mn=min(u.size(),v.size()),r=0;
   while(r<mn&&u[r]==v[r])r++;
   if(r>=3&&r*2>=mx)h=.15f*(r-.4*mx)/mx;
   if(mn>=6){int c=0;for(int z=0;z<=(int)u.size()-3;z++)c+=v.find(u.substr(z,3))!=string::npos;if(c>=2)h=max(h,.12f*c/(mx-2));}
  }
  prior[k]=h;l[k]={1+h*170,1+h*170};
 }
 int T=omp_get_max_threads();
 Jump ja,jb;ja.init();jb.init();vector<string> results(N);
 for(int it=0;it<=10;it++){
  vector<vector<Lex>>c(T,vector<Lex>(K));
  vector<vector<float>> ca(T,vector<float>(en.n())),cb(T,vector<float>(de.n()));
  double da[2*L+1]{},db[2*L+1]{},LL=0;
  #pragma omp parallel reduction(+:da,db,LL)
  {
   int t=omp_get_thread_num();unique_ptr<Work>w(new Work);unique_ptr<Mat>post(new Mat);
   #pragma omp for schedule(static,256)
   for(int s=0;s<N;s++){
    int n=x[s].size(),m=y[s].size();if(!n)continue;
    for(int j=0;j<n;j++)for(int i=0;i<m;i++)w->q[i][j]=l[offsets[s][j*m+i]].a;
    LL+=w->hmm(x[s],y[s],nfa.data(),ja,da,ca[t].data(),post->a,it);
    for(int j=0;j<n;j++)for(int i=0;i<m;i++)w->q[j][i]=l[offsets[s][j*m+i]].b;
    LL+=w->hmm(y[s],x[s],nfb.data(),jb,db,cb[t].data(),post->b,it);
    if(it==10){post->write(x[s],y[s],results[s]);continue;}
    for(int j=0;j<n;j++)for(int i=0;i<m;i++){
     float p=post->a[i][j],q=post->b[j][i];
     if(p+q<.00005)continue;
     Lex&ac=c[t][offsets[s][j*m+i]];
     float mix=it<3?.4f:.72f;
     ac.a+=p*(1-mix+mix*q);ac.b+=q*(1-mix+mix*p);
    }
   }
  }
  msg("iter",it,"LL",LL*1e-6);
  if(it==10)break;
  if(it>=4){ja.update(da);jb.update(db);}
  auto nullupd=[&](Vocab&v,vector<vector<float>>&nc,vector<float>&pr){
   double sum=0;
   for(int i=0;i<v.n();i++){
    float z=0;for(int t=0;t<T;t++)z+=nc[t][i];pr[i]=z+.012*v.cnt[i];sum+=pr[i];
   }
   for(float &p:pr)p/=sum;
  };
  nullupd(en,ca,nfa);nullupd(de,cb,nfb);
  vector<double> sa(de.n(),0.),sb(en.n(),0.);
  vector<vector<double>>bb(T,vector<double>(en.n()));
  #pragma omp parallel for schedule(dynamic,64)
  for(int a=0;a<de.n();a++){
   auto&z=bb[omp_get_thread_num()];
   for(int k=start[a];k<start[a+1];k++){
    float p=0,q=0;
    for(int t=0;t<T;t++)p+=c[t][k].a,q+=c[t][k].b;
    float d=(it<2?.025:.065);
    p=p*p/(p+d)+prior[k];q=q*q/(q+d)+prior[k];
    l[k]={p,q};sa[a]+=p;z[tgt[k]]+=q;
   }
  }
  for(auto&z:bb)for(int i=0;i<en.n();i++)sb[i]+=z[i];
  vector<float> gs(size),ga(de.n()),gb(en.n());
  for(int a=0;a<de.n();a++)for(int k=start[a];k<start[a+1];k++){
   int b=tgt[k];float m=.5f*(l[k].a+l[k].b);gs[grp[k]]+=m;ga[ad[a]]+=m;gb[bd[b]]+=m;
  }
  #pragma omp parallel for schedule(dynamic,64)
  for(int a=0;a<de.n();a++)for(int k=start[a];k<start[a+1];k++){
   int b=tgt[k];
   int g=ad[a],h=bd[b];float a0=de.cnt[a]*1.f/adcount[g],b0=en.cnt[b]*1.f/bdcount[h];
   float ma=3*(1-a0),mb=3*(1-b0),joint=gs[grp[k]];
   l[k].a=(l[k].a+ma*b0*joint/(ga[g]+.3))/(sa[a]+ma+.15)+.03*(en.cnt[b]+.1)/3.3e6;
   l[k].b=(l[k].b+mb*a0*joint/(gb[h]+.3))/(sb[b]+mb+.15)+.03*(de.cnt[a]+.1)/3.1e6;
  }
 }
 ofstream out("align");for(auto &s:results)out<<s<<'\n';
}
