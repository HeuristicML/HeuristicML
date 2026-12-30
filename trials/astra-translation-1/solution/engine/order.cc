#include "order.h"
namespace {
// Categorical CART for probabilistic binary decisions. Select subsets of
// categorical values using smoothed in-node proportions, Gini reduction,
// and a penalty for high-cardinality tests. Subsample rows and features.
constexpr int CAT=512,F=30;
using Query=array<unsigned short,F>;
struct Sample{Query x;unsigned y;};
struct Tree {
 struct Node {
  int f=-1;U left=0,right=0;float p=0;bitset<CAT> mask;
 };
 vector<Node> nodes;
 int features=14,minleaf=54;
 float penalty=.46f;
 mt19937 rng;
 int grow(Sample* s,int n,int depth){
  int head=nodes.size();nodes.emplace_back();
  int y=0;for(int i=0;i<n;i++)y+=s[i].y;
  float p=float(y+.5)/(n+1);nodes[head].p=p;
  if(depth==0||y<6||y==n||n<minleaf*2)return head;
  array<int,F> cols;iota(cols.begin(),cols.end(),0);
  for(int i=0;i<features;i++)swap(cols[i],cols[i+rng()%(F-i)]);
  array<array<L,CAT>,F> hist;
  fill_n(&hist[0],features,array<L,CAT>());
  for(int i=0;i<n;i++){
   L v=(1ULL<<32)+s[i].y;
   for(int j=0;j<features;j++)hist[j][s[i].x[cols[j]]]+=v;
  }
  double best=.24;
  bitset<CAT> choice;
  int field=-1;
  struct Rank {float z;int j;bool operator<(const Rank& b)const{return z<b.z;}};
  array<Rank,CAT> order;
  for(int f=0;f<features;f++){
   int m=0;float df=0;auto& h=hist[f];
   for(int j=0;j<CAT;j++)if(h[j]){
    int a=h[j]>>32,b=U(h[j]);
    order[m++]={(b+10*p)/(a+10),j};df+=min(1.f,a*.14f);
   }
   if(m<2)continue;
   sort(order.begin(),order.begin()+m);
   int a=0,b=0,cut=0;
   double adjust=penalty*max(0.f,df-2)*p*(1-p);
   for(int i=0;i<m-1;i++){
    int j=order[i].j;
    a+=h[j]>>32;b+=U(h[j]);
    if(a<minleaf||n-a<minleaf||order[i].z==order[i+1].z)continue;
    double diff=b-double(a)*y/n;
    double gain=diff*diff*n/(double(a)*(n-a))-adjust;
    if(gain>best){best=gain;cut=i+1;}
   }
   if(cut>0){
    field=cols[f];choice.reset();float t=(order[cut-1].z+order[cut].z)/2;
    for(int i=0;i<cut;i++)choice[order[i].j]=1;
    if(t>=p)for(int j=0;j<CAT;j++)if(!h[j])choice[j]=1;
   }
  }
  if(field>=0){
   int nl=partition(s,s+n,[&](const Sample& a){return choice[a.x[field]];})-s;
   auto a=grow(s,nl,depth-1);
   auto b=grow(s+nl,n-nl,depth-1);
   nodes[head]={field,U(a),U(b),p,choice};
  }
  return head;
 }
 float predict(const Query& x)const{
  auto node=nodes.data();
  while(node->f>=0)node=nodes.data()+(node->mask[x[node->f]]?node->left:node->right);
  return node->p;
 }
};
// Supervision from automatic alignments. For each pair of source
// positions i < j with aligned words, the event of interest is the centroid
// of i's target locations lying to the right of j's. Sampled training
// distances are biased toward close pairs where inversions are common.
struct PairData {
 const Str& cls;const Corpus& c;
 Str word;
 vector<vector<float>> pos;
 int range=18;
 PairData(const Corpus& c,const Bitext& a,const Str& cls):cls(cls),c(c),word(cls.size()){
  Str all(word.size());iota(all.begin(),all.end(),0);
  sort(all.begin(),all.end(),[&](U x,U y){return c.fc[x]>c.fc[y];});
  word[BOS]=1;word[EOS]=2;
  for(U i=0;i<CAT-4;i++)word[all[i]]=4+i;
  for(U l=0;l<a.size();l++){
   vector<float> y(c.src[l].size());Str cnt(y.size());
   for(auto [i,j]:a[l])if(i>=0&&j>=0)y[i]+=j,cnt[i]++;
   for(U i=0;i<y.size();i++)y[i]=cnt[i]?y[i]/cnt[i]:-1;
   pos.push_back(move(y));
  }
 }
 Query query(const Str& x,int a,int b)const{
  Query q;int h=0,n=x.size();
  auto at=[&](int i){return i<0?BOS:i>=n?EOS:x[i];};
  for(int w:{a,b}){
   for(int i=w-3;i<=w+3;i++)q[h++]=cls[at(i)];
   for(int i=w-2;i<=w+2;i++)q[h++]=word[at(i)];
  }
  q[h++]=b-a;q[h++]=min(a,12);q[h++]=min(n-b-1,12);
  U best=CAT-1,second=CAT-1;
  for(int i=a+1;i<b;i++){
   U u=word[x[i]];if(!u)continue;
   if(u<best)second=best,best=u;
   else if(u<second)second=u;
  }
  q[h++]=best;q[h++]=second;q[h++]=cls[at((a+b)/2)];
  return q;
 }
 void train(Tree& t,U seed,int n,int stop)const{
  t.rng.seed(seed);vector<Sample> s;s.reserve(n);
  while((int)s.size()<n){
   U id=t.rng()%stop;
   auto& x=c.src[id];auto& y=pos[id];int len=x.size();
   for(int i=0;i<len-1;i++)if(y[i]>=0){
    int d=t.rng()%4;
    int j=i+1+t.rng()%(d==0?2:d==1?6:range);
    if(j>=len||y[j]<0)continue;
    s.push_back({query(x,i,j),U(y[i]>y[j])});
   }
  }
  t.grow(s.data(),s.size(),21);
 }
};
}
Orders ordering(const Corpus& c,const Bitext& align,const Str& cls){
 Orders ord(c.test.size());
 for(U i=0;i<ord.size();i++)ord[i].resize(c.test[i].size()*c.test[i].size());
 int T=36,n=3000000;
 PairData data(c,align,cls);
 vector<Tree> forest(T);
 int stop=align.size();
 msg()<<"fitting order forest: "<<n<<" x "<<T<<"\n";
 #pragma omp parallel for schedule(dynamic,1)
 for(int j=0;j<T;j++){
  data.train(forest[j],mix(j+13293),n,stop);
  if(j%8==0)msg()<<"tree "<<j<<" nodes "<<forest[j].nodes.size()<<"\n";
 }
 auto predict=[&](const Str& x,int i,int j){
  auto q=data.query(x,i,j);double p=0;
  for(auto& t:forest)p+=t.predict(q);
  return p/T;
 };
 #pragma omp parallel for schedule(dynamic,8)
 for(U l=0;l<c.test.size();l++){
  const auto& s=c.test[l];int m=s.size();
  for(int i=0;i<m;i++)for(int j=i+1;j<min(m,i+data.range+1);j++)ord[l][m*i+j]=predict(s,i,j);
 }
 msg()<<"predicted inversion probabilities\n";
 return ord;
}
