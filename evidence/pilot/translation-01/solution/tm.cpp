#include "phrase.h"
struct Point {int q;uint8_t i,j,u,v;uint8_t prev,next;}; // exclusive end
struct Extract {U key;Point p;int sid;};
struct Temp {
 U key;
 int count;
 int ori[6];
 U links;
};
struct Found {U key;int n;Temp *e;};
using Map=unordered_map<U,int,Hasher>;
int main(int argc,char**argv){
 omp_set_num_threads(4);readtrain();
 int ns=src.size();vector<V> in;
 for(int i=1;i<argc;i++)readin(in,argv[i]);
 Map index;index.reserve(1500000);
 for(int i=4;i<ns;i++)index.emplace(U(i),index.size());
 for(auto&l:in)for(int i=0;i<l.size();i++){U k=0;for(int j=i;j<min<int>(i+L,l.size());j++){k=append(k,l[j]);index.emplace(k,index.size());}}
 V lens(index.size());vector<U> srckeys(index.size());for(auto [k,i]:index)srckeys[i]=k;
 tick("phrases "+to_string(index.size()));
 auto all=aligned();LexTable lex;lex.train(all);
 tick("lex");
 const int T=4;vector<Extract> es[T];vector<U> ts[T];
 #pragma omp parallel for schedule(static)
 for(int id=0;id<all.size();id++){
   int th=omp_get_thread_num();auto &ev=es[th];auto&tv=ts[th];
   auto&q=all[id];int n=q.n,m=q.m;
   int left[200],right[200],lp[200],rp[200];
   for(int i=0;i<=n;i++)left[i]=!i||q.a[i-1]?i-1:left[i-1];
   for(int i=n;i>=0;i--)right[i]=i==n||q.a[i]?i:right[i+1];
   for(int i=0;i<=m;i++)lp[i]=!i||q.b[i-1]?i-1:lp[i-1];
   for(int i=m;i>=0;i--)rp[i]=i==m||q.b[i]?i:rp[i+1];
   U target[200][L+1];
   for(int i=0;i<m;i++){U k=target[i][0]=0;for(int j=i;j<min(m,i+L);j++)target[i][j-i+1]=k=append(k,q.t[j]);}
   auto covered=[&](int i,int u){if(i<0||i>=n||u<0||u>=m)return i<0?u<0:i>=n&&u>=m;return q.b[u].hi>=i&&q.b[u].lo<=i;};
   for(int i=0;i<n;i++){
     U k=0;int lo=m,hi=-1,low=n,high=-1;
     for(int r=i;r<n&&r<i+L;r++){
       k=append(k,q.s[r]);int j=r+1;
       if(!q.a[r]&&r-left[j]>2&&left[j]>=i)break;
       if(!q.a[r]&&hi<0){
         if(r==i){int sid=index.at(k);ev.push_back({0,{id,(uint8_t)i,(uint8_t)j,0,0,0,0},sid});}
         if(r>=i+1)break;continue;
       }
       if(q.a[r]){
         int l=q.a[r].lo,h=q.a[r].hi;
         if(hi<0)lo=l,hi=l-1;
         if(max(hi,h)-min(lo,l)>=L)break;
         for(int p=l;p<lo;p++){low=min(low,q.b[p].lo);high=max(high,q.b[p].hi);}
         for(int p=hi+1;p<=h;p++){low=min(low,q.b[p].lo);high=max(high,q.b[p].hi);}
         lo=min(lo,l);hi=max(hi,h);
       }
       if(low<i)break;
       if(high>r)continue;
       auto pos=index.find(k);int sid=pos==index.end()?-1:pos->second;
       int pprev=lp[lo],pnext=rp[hi+1];
       int prev=covered(left[i],pprev)?0:covered(right[j],pprev)?1:2;
       int next=covered(right[j],pnext)?0:covered(left[i],pnext)?1:2;
       for(int u=lo;u>=max(pprev+1,lo-2);u--)for(int v=hi+1;v<=min(pnext,hi+3)&&v<=u+L;v++){
         U h=target[u][v-u];tv.push_back(h);
         if(sid>=0)ev.push_back({h,{id,(uint8_t)i,(uint8_t)j,(uint8_t)u,(uint8_t)v,(uint8_t)prev,(uint8_t)next},sid});
       }
     }
   }
 }
 vector<Extract> ex;vector<U> targets;
 {size_t n=0,m=0;for(int i=0;i<T;i++){n+=es[i].size();m+=ts[i].size();}ex.reserve(n);targets.reserve(m);}
 for(int i=0;i<T;i++){ex.insert(ex.end(),es[i].begin(),es[i].end());targets.insert(targets.end(),ts[i].begin(),ts[i].end());es[i].clear();es[i].shrink_to_fit();ts[i].clear();ts[i].shrink_to_fit();}
 tick("extracted "+to_string(ex.size())+" of "+to_string(targets.size()));
 #pragma omp parallel sections
 {
 #pragma omp section
 {sort(targets.begin(),targets.end());}
 #pragma omp section
 {sort(ex.begin(),ex.end(),[](const Extract&a,const Extract&b){return tie(a.sid,a.key)<tie(b.sid,b.key);});}
 }
 tick("sorted");
 struct Row {U k;vector<PairEntry> entries;};
 V start(index.size()+1);int offset=0;for(int i=0;i<index.size();i++){start[i]=offset;while(offset<ex.size()&&ex[offset].sid==i)offset++;}start.back()=offset;
 vector<Row> rows(index.size());
 #pragma omp parallel for schedule(dynamic,24)
 for(int sid=0;sid<index.size();sid++){
   int count=start[sid+1]-start[sid];if(!count)continue;
   auto&r=rows[sid];r.k=srckeys[sid];int sl=ex[start[sid]].p.j-ex[start[sid]].p.i;
   V ori(6);int null=0;
   for(int e=start[sid];e<start[sid+1];e++){
     auto&x=ex[e];if(!x.key)null++;else{ori[x.p.prev]++;ori[x.p.next+3]++;}
   }
   vector<pair<float,int>> ranked;
   for(int e=start[sid],end;e<start[sid+1];e=end){
     auto&x=ex[e];int o[6]={};end=e;
     for(;end<start[sid+1]&&ex[end].key==x.key;end++){
       auto&p=ex[end].p;o[p.prev]++;o[3+p.next]++;
     }
     auto&p=x.p;PairEntry h{};h.len=p.v-p.u;h.count=end-e;
     auto&q=all[p.q];copy(q.t.begin()+p.u,q.t.begin()+p.v,h.p);
     int rev=0;
     if(x.key){auto ab=equal_range(targets.begin(),targets.end(),x.key);rev=ab.second-ab.first;}
     float d=h.count==1?.71f:h.count==2?.86f:1.f;
     h.dir=logf((h.count-d)/count);h.inv=logf((h.count-d)/(x.key?rev:450000));
     float best=-1e20;
     for(int j=e;j<min(end,e+50);j++){
       auto [id,l,z,a,b,m1,m2]=ex[j].p;auto&u=all[id];
       int ct[L]={},cs[L]={};float pt[L]={},ps[L]={};
       U al=0;
       for(auto [f,g]:u.links)if(f>=l&&f<z&&g>=a&&g<b){
         int fi=f-l,gi=g-a;auto w=lex.at(u.s[f],u.t[g]);
         ct[gi]++;pt[gi]+=w.e;cs[fi]++;ps[fi]+=w.f;al|=U(1)<<(gi*L+fi);
       }
       float ld=0,li=0;
       for(int i=0;i<h.len;i++)ld+=logf((ct[i]?pt[i]/ct[i]:lex.at(0,u.t[a+i]).e)+1e-8f);
       for(int i=0;i<sl;i++)li+=logf((cs[i]?ps[i]/cs[i]:lex.at(u.s[l+i],0).f)+1e-8f);
       if(ld+li>best){h.ld=ld;h.li=li;h.links=al;best=ld+li;}
     }
     for(int i=0;i<6;i++){
       float prior=i%3==0?.762f:i%3==1?.079f:.159f;
       float prob=(ori[i]+14*prior)/(count-null+14);
       h.ori[i]=x.key?logf((o[i]+3.1f*prob)/(h.count+3.1f)):logf(prior);
     }
     r.entries.push_back(h);
   }
   // prune the long tail of unrelated singletons
   int limit=sl==1?220:110;
   if(r.entries.size()>limit){
    auto est=[](const PairEntry&h){return !h.len?1e5f:h.dir+.47f*h.inv+.44f*h.ld+.38f*h.li-1.13f*h.len;};
    nth_element(r.entries.begin(),r.entries.begin()+limit,r.entries.end(),[&](auto&a,auto&b){return est(a)>est(b);});r.entries.resize(limit);
   }
 }
 tick("entries");
 FILE*f=fopen("pt","wb");long long n=0,m=0;for(auto&r:rows)if(!r.entries.empty()){dump(f,r.k);dump(f,r.entries);n++;m+=r.entries.size();}
 dump(f,U(0));fclose(f);cerr<<n<<" phrases with "<<m<<" pairs\n";
 tick("done");
}
