#include "phrase.h"
#include "tags.h"
namespace Tags {
// A second, contextual source partition. Sparse-support latent-state HMM.
// Alignments provide a noisy auxiliary observation at fit time only.
const int P=12,C=248,Y=150;
struct Emission {
 int n=0;
 int tag[P];float prior[P],p[P];
};
struct Counts {
 vector<array<float,P>> word;
 float trans[C][C];
 float enlab[C][Y];
 void clear(){word.assign(src.size(),{});memset(trans,0,sizeof(trans));memset(enlab,0,sizeof(enlab));}
};
struct Tagger {
 vector<Emission> lex;
 vector<V> query;
 vector<vector<unsigned char>> label;
 float trans[C][C],target[C][Y];
 Counts data[4];
 void candidates(){
   // Distributional cluster, plus candidates from suffixes, with more sharing for rare words.
   V mass(C),second(C),which(130);for(int i=4;i<src.size();i++)mass[dc[i]]+=src.freq[i];
   iota(which.begin(),which.end(),0);sort(which.begin()+4,which.end(),[&](int i,int j){return mass[i]>mass[j];});
   int count=130;for(int i=4;i<which.size();i++)if(count<C)second[which[i]]=count++;
   unordered_map<string,array<float,130>> aff;
   for(int w=4;w<src.size();w++)if(src.freq[w]>=6){
     string s=src.names[w];float val=min(5.f,powf(src.freq[w],.22f));
     for(int j=0;j<=min<int>(s.size(),4);j++)aff[s.substr(s.size()-j)][dc[w]]+=val;
   }
   lex.resize(src.size());
   for(int w=4;w<src.size();w++){
     string s=src.names[w];int f=src.freq[w];array<float,130> a{};
     for(int j=0;j<=min<int>(s.size(),4);j++){
       auto it=aff.find(s.substr(s.size()-j));if(it==aff.end())continue;
       auto&z=it->second;float r=accumulate(z.begin(),z.end(),0.f),k=10.f;
       for(int t=4;t<130;t++)a[t]=(a[t]*k+z[t])/(k+r);
     }
     if(f)a[dc[w]]+=f>8?12.f:f>=4?2.f:f>=2?.4f:.08f;
     vector<pair<float,int>> rank;
     for(int t=4;t<130;t++){
       rank.emplace_back(a[t]*(second[t]?.65f:1.f),t);
       if(second[t])rank.emplace_back(a[t]*.35f,second[t]);
     }
     int size=f>=120?3:f>=19?5:f>=6?8:P;partial_sort(rank.begin(),rank.begin()+size,rank.end(),greater<pair<float,int>>());
     auto&v=lex[w];v.n=size;float total=0;
     for(int j=0;j<size;j++){v.tag[j]=rank[j].second;total+=v.prior[j]=rank[j].first+.0001f;}
     for(int j=0;j<size;j++)v.prior[j]/=total;
   }
   lex[BOS].n=1;lex[BOS].tag[0]=BOS;lex[EOS].n=1;lex[EOS].tag[0]=EOS;
   auto sent=aligned();label.resize(sent.size());vector<V> totals(130,V(Y));
   for(int k=0;k<sent.size();k++){
     auto&q=sent[k];for(int i=0;i<q.n;i++){int y=q.a[i]?ec[q.t[q.a[i].lo]]:0;label[k].push_back(y);totals[dc[q.s[i]]][y]++;}
   }
   V mode(130);for(int i=4;i<130;i++)mode[i]=max_element(totals[i].begin(),totals[i].end())-totals[i].begin();
   auto&b=data[0];for(auto&d:data)d.clear();
   for(int k=0;k<de.size();k++){
      int prev=BOS;
      for(int i=0;i<de[k].size();i++){
        int w=de[k][i],y=label[k][i],c=dc[w];auto&v=lex[w];int j=0;
        if(y!=mode[c]&&second[c]&&v.tag[1]==second[c])j=1;
        b.trans[prev][v.tag[j]]++;b.enlab[v.tag[j]][y]++;b.word[w][j]++;prev=v.tag[j];
      }
      b.trans[prev][EOS]++;
   }
 }
 void normalize(float anneal){
   double wt[C]={};
   for(int w=4;w<lex.size();w++){
     auto&v=lex[w];for(int j=0;j<v.n;j++){
       float x=(2.7f+.028f*src.freq[w])*v.prior[j]+.006f;
       for(auto&d:data)x+=d.word[w][j];
       v.p[j]=x;wt[v.tag[j]]+=x;
     }
   }
   for(int w=4;w<lex.size();w++){auto&v=lex[w];for(int j=0;j<v.n;j++)v.p[j]/=(wt[v.tag[j]]+.1);}
   for(int t=0;t<C;t++){
     float total=0;for(int j=0;j<C;j++){
       float x=.18f;for(auto&d:data)x+=d.trans[t][j];total+=trans[t][j]=x;
     }
     for(int j=0;j<C;j++)trans[t][j]/=total;
     float s=0;for(int j=0;j<Y;j++){
       float x=.32f;for(auto&d:data)x+=d.enlab[t][j];s+=target[t][j]=x;
     }
     for(int j=0;j<Y;j++)target[t][j]=powf(target[t][j]/s,anneal);
   }
   for(auto&d:data)d.clear();
 }
 void process(const V&s,int k,vector<uint8_t>*out){
   int n=s.size();auto&d=data[omp_get_thread_num()];
   struct State {float a[P],b[P];};State f[n+1];f[0].a[0]=1;
   for(int i=1;i<=n;i++){
     auto&v=lex[s[i-1]];auto&u=lex[i==1?BOS:s[i-2]];float z=0;
     for(int j=0;j<v.n;j++){
       int t=v.tag[j];float p=0;
       for(int l=0;l<u.n;l++)p+=f[i-1].a[l]*trans[u.tag[l]][t];
       float y=v.p[j]*(out?1.f:target[t][label[k][i-1]]);f[i].b[j]=y;z+=f[i].a[j]=p*y;
     }
     for(int j=0;j<v.n;j++){f[i].a[j]/=z;f[i].b[j]/=z;}
   }
   float back[P],total=0;if(out)out->resize(n);if(!n)return;
   auto&v=lex[s.back()];
   for(int j=0;j<v.n;j++){back[j]=trans[v.tag[j]][EOS];total+=back[j]*f[n].a[j];}
   for(int j=0;j<v.n;j++){back[j]/=total;if(!out)d.trans[v.tag[j]][EOS]+=back[j]*f[n].a[j];}
   for(int i=n;i>=1;i--){
     auto&v=lex[s[i-1]];auto&u=lex[i==1?BOS:s[i-2]];float b[P],best=-1;
     for(int j=0;j<v.n;j++){
       float z=f[i].a[j]*back[j];int t=v.tag[j];b[j]=f[i].b[j]*back[j];
       if(out){if(z>best)best=z,(*out)[i-1]=t;}
       else {d.word[s[i-1]][j]+=z;d.enlab[t][label[k][i-1]]+=z;}
     }
     for(int l=0;l<u.n;l++){
       float z=0;int p=u.tag[l];
       for(int j=0;j<v.n;j++){
         int t=v.tag[j];float y=b[j]*trans[p][t];z+=y;
         if(!out)d.trans[p][t]+=y*f[i-1].a[l];
       }
       back[l]=z;
     }
   }
 }
 void run(string path){
    readtrain();readin(query,path);readclasses();candidates();tick("tag candidates");
    for(int i=0;i<10;i++){
      normalize(.41f-.026f*i);
      #pragma omp parallel for schedule(static)
      for(int k=0;k<de.size();k++)process(de[k],k,nullptr);
    }
    normalize(0);trainTags.resize(de.size());queryTags.resize(query.size());
    #pragma omp parallel for
    for(int k=0;k<de.size();k++)process(de[k],k,&trainTags[k]);
    #pragma omp parallel for
    for(int k=0;k<query.size();k++)process(query[k],k,&queryTags[k]);
    file(true);tick("tags saved");
 }
} tagger;
}
int main(int argc,char**argv){omp_set_num_threads(4);Tags::tagger.run(argv[1]);}
