// Randomized multi-class trees shared between the lexical predictors and
// link-context reranking. Each tree uses a shuffled subsample. In each node
// consider a random subset of fields, split categorical values into two
// groups by impurity reduction and smooth the leaf using its ancestors.
constexpr int R=4,F=R*4+6,NC=512,K=LABELS;
using X=array<uint16_t,F>;
struct Rec {X x;U label;};
using Bin=array<int,K>;
struct Learner {
 int minleaf=9,ntry=9;
 float sm=12.f,pen=.18f;
 mt19937 rng;
 struct Node {
  Prob p;
  bitset<NC> mask;
  int field=-1,left=-1,right=-1;
 };
 vector<Node> tree;
 array<Bin,NC> hist;
 Str rank;
 int grow(Rec* a,int n,int depth,const Prob& parent){
  int node=tree.size();tree.emplace_back();
  Bin count={};
  for(int i=0;i<n;i++)count[a[i].label]++;
  Prob p;float h=1;
  for(int k=0;k<K;k++){
   p[k]=float(count[k])/n;
   h-=p[k]*p[k];
   tree[node].p[k]=(count[k]+sm*parent[k])/(n+sm);
  }
  if(h*n<4||depth==0||n<minleaf*2)return node;
  array<int,F> order;iota(order.begin(),order.end(),0);
  int col=-1;float top=.45f;
  bitset<NC> sel;
  auto& cats=rank;
  for(int z=0;z<ntry;z++){
   int j=z+rng()%(F-z);swap(order[j],order[z]);int f=order[z];
   cats.clear();array<int,NC> total={};
   for(int i=0;i<n;i++){
    U t=a[i].x[f];
    if(!total[t]++){hist[t]={};cats.push_back(t);}
    hist[t][a[i].label]++;
   }
   if(cats.size()<2)continue;
   // Use the label with largest explained variance to order categories
   Prob importance={};float df=0;
   for(U t:cats){
    float d=1.f/(total[t]+5);
    df+=min(1.f,total[t]*.25f);
    for(int k=0;k<K;k++){
     float r=hist[t][k]-total[t]*p[k];importance[k]+=r*r*d;
    }
   }
   int which=max_element(importance.begin(),importance.end())-importance.begin();
   array<float,NC> value;
   for(U t:cats)value[t]=(hist[t][which]+6*p[which])/(total[t]+6);
   sort(cats.begin(),cats.end(),[&](U x,U y){return value[x]<value[y];});
   int nx=0,cut=-1;Bin ny={};
   for(int i=0;i<(int)cats.size()-1;i++){
    U t=cats[i];nx+=total[t];
    float g=0;
    for(int k=0;k<K;k++){
     float d=(ny[k]+=hist[t][k])-p[k]*nx;
     g+=d*d;
    }
    if(nx<minleaf||n-nx<minleaf||value[t]==value[cats[i+1]])continue;
    g=g*n/(float(nx)*(n-nx))-pen*max(0.f,df-2)*h;
    if(g>top)top=g,cut=i;
   }
   if(cut>=0){
    col=f;
    float q=(value[cats[cut]]+value[cats[cut+1]])*.5f;
    if(q>=p[which])sel.set();else sel.reset();
    for(int i=0;i<(int)cats.size();i++)sel[cats[i]]=i<=cut;
   }
  }
  if(col>=0){
   int l=partition(a,a+n,[&](auto& r){return sel[r.x[col]];})-a;
   auto back=tree[node].p;
   int left=grow(a,l,depth-1,back),right=grow(a+l,n-l,depth-1,back);
   tree[node].field=col;tree[node].mask=sel;
   tree[node].left=left;tree[node].right=right;
  }
  return node;
 }
 const Prob& eval(const X& x)const{
  auto p=tree.data();
  while(p->field>=0)p=tree.data()+(p->mask[x[p->field]]?p->left:p->right);
  return p->p;
 }
 void run(vector<Rec>& a,const vector<Rec>& test,vector<Prob>& out,const Prob& prior,int trees){
  out.assign(test.size(),Prob());
  int n=round(a.size()*.82f);
  for(int it=0;it<trees;it++){
   shuffle(a.begin(),a.end(),rng);tree.clear();
   grow(a.data(),n,18,prior);
   for(U i=0;i<test.size();i++){
    auto& p=eval(test[i].x);
    for(int k=0;k<K;k++)out[i][k]+=p[k];
   }
  }
  for(auto& q:out)for(auto& x:q)x/=trees;
 }
};
