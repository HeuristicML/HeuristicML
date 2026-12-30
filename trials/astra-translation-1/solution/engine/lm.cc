#include "lm.h"
// Interpolated modified Kneser-Ney on all observed n-grams. Keep the
// log conditional probabilities on an automaton with suffix/backoff links.
void LM::build(const Text& tgt,int V,int order){
 Str text,len;
 for(auto& t:tgt){
  text.push_back(BOS);len.push_back(1);
  for(U w:t){text.push_back(w);len.push_back(len.back()+1);}
  text.push_back(EOS);len.push_back(len.back()+1);
 }
 U N=text.size();
 Str hist=text;
 st.resize(V);uni.resize(V);
 vector<int> num(V);
 {
  Flat<bool> types(1<<19);
  for(U i=1;i<N;i++)if(len[i]>1){
   bool& done=types[pairKey(text[i-1],text[i])];
   if(!done){num[text[i]]++;done=true;}
  }
  for(int i=0;i<V;i++)uni[i]={(num[i]||i==BOS)?U(i):UNK,float(log((num[i]?num[i]:.5)/(types.sz+.5)))};
 }
 arcs.init((order-1)*N*.48);
 struct Rec {L key;U left,pos; bool operator<(const Rec& o)const{return key!=o.key?key<o.key:left<o.left;}};
 vector<Rec> ix; ix.reserve(N);
 for(int n=2;n<=order;n++){
  ix.clear();
  for(U p=1;p<N;p++)if(len[p]>=U(n))ix.push_back({pairKey(hist[p-1],text[p]),len[p]>U(n)?text[p-n]:0,p});
  sort(ix.begin(),ix.end());
  struct Node {L key;U cnt,next;};
  vector<Node> nodes;
  nodes.reserve(ix.size());
  int nc[5]={};
  for(U k=0,z;k<ix.size();k=z){
   Rec x=ix[k];
   U to=hist[x.pos];
   if(n<order){U id=st.size();st.push_back({to,0});to=id;}
   U cnt=0;
   for(z=k;z<ix.size()&&ix[z].key==x.key;z++){
    if(n==order||!x.left||z==k||ix[z-1].left!=ix[z].left)cnt++;
    hist[ix[z].pos]=to;
   }
   nodes.push_back({x.key,cnt,to});
   if(cnt<=4)nc[cnt]++;
  }
  double y=nc[1]/double(nc[1]+2*nc[2]+1);
  double d[4]={};
  for(int i=1;i<=3;i++)d[i]=clamp(i-(i+1)*y*nc[i+1]/(nc[i]+1.),.1,i-.01);
  for(U k=0,z;k<nodes.size();k=z){
   U h=nodes[k].key>>32;
   double norm=0,bow=0;
   for(z=k;z<nodes.size()&&(nodes[z].key>>32)==h;z++){
    auto a=nodes[z];
    norm+=a.cnt;bow+=d[min(a.cnt,3u)];
   }
   st[h].bow=log(bow/norm);
   for(U i=k;i<z;i++){
    auto a=nodes[i];
    U lo=st[h].lo;
    double lower=exp(step(lo,U(a.key)));
    double p=(a.cnt-d[min(a.cnt,3u)]+bow*lower)/norm;
    st[h].mask|=1ULL<<(a.key&63);
    arcs[a.key]={a.next,float(log(p))};
   }
  }
  msg()<<n<<"-gram "<<nodes.size()<<" D "<<d[1]<<' '<<d[2]<<' '<<d[3]<<"\n";
 }
}
