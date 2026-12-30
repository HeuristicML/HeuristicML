#include "pool.h"
#include "util.h"
namespace Utility {
LM back,bcls;
V dummy;vector<V> devref;
LexTable lex;
// Sentence-level retrieval features, using an inverted index of German subphrases.
struct Retrieval {
 unordered_map<U,V,Hasher> index;
 unordered_map<U,int,Hasher> english;
 void build(){
   index.reserve(4300000);english.reserve(5600000);
   for(int i=0;i<de.size();i++){
    auto&s=de[i];auto&t=en[i];
    for(int l=0;l<s.size();l++){U h=0;for(int j=l;j<min<int>(l+3,s.size());j++)index[h=append(h,s[j])].push_back(i);}
    for(int l=0;l<t.size();l++){U h=0;for(int j=l;j<min<int>(l+4,t.size());j++)english[h=append(h,t[j])]++;}
   }
 }
 int count(U h)const{auto it=english.find(h);return it==english.end()?0:it->second;}
} ret;
struct Hits {
 float mx=0,mass=0,ct=0;int last=0;
};
struct Retriever {
 F overlap;
 unordered_map<U,Hits,Hasher> hits;
 void get(const V&s){
    hits.clear();overlap.assign(de.size(),0.f);
    V ids;ids.reserve(85000);
    unordered_set<U,Hasher> done;
    for(int i=0;i<s.size();i++){
      U h=0;for(int j=i;j<min<int>(s.size(),i+3);j++){
        h=append(h,s[j]);if(!done.insert(h).second)continue;
        auto it=ret.index.find(h);if(it==ret.index.end())continue;
        auto&v=it->second;if(v.size()>62000)continue;
        float x=(1+.52f*(j-i))*powf(logf(1.f+160000.f/(v.size()+2)),1.35f);
        int last=-1;
        for(int k:v)if(last!=k){last=k;if(!overlap[k])ids.push_back(k);overlap[k]+=x;}
      }
    }
    for(int i:ids)overlap[i]/=sqrtf(de[i].size()+6.f);
    auto cmp=[&](int a,int b){return overlap[a]>overlap[b];};
    if(ids.size()>100){nth_element(ids.begin(),ids.begin()+100,ids.end(),cmp);ids.resize(100);}
    sort(ids.begin(),ids.end(),cmp);if(ids.empty())return;
    float denom=0;
    for(int k:ids){float r=overlap[k]/overlap[ids[0]],wt=powf(r,6.f);denom+=wt;auto&t=en[k];
      for(int l=0;l<t.size();l++){U h=0;for(int j=l;j<min<int>(l+4,t.size());j++){
         auto&v=hits[h=append(h,t[j])];if(v.last==k+1)continue;v.last=k+1;v.mx=max(v.mx,r);v.mass+=wt;v.ct++;
      }}
    }
    for(auto&x:hits)x.second.mass/=denom;
 }
};
struct State {
  Cache word,cls,bw,bc;
  Retriever retrieve;
  void init(){word.init(model.lm);cls.init(model.clm);bw.init(back);bc.init(bcls);}
};
struct Vote {
 U h;
 int order,ordinal,hyp,left,seen=0,ct=0,samples=0;
 float smax=0,post=0,best=-1e6,rb=0,reverse=-1e6;
};
const int K=24;
struct Token {
 float x[K]={};
 int anchor=-1,block=0;
};
struct Grams {
 const V& srcw;
 int sid;
 State&state;
 Candidate&pool;
 List& out;
 vector<Vote> votes;
 unordered_map<U,int,Hasher> index;
 vector<vector<Token>> info;
 int nsrc,ncand;
 float top=-1e9,rtop=-1e9,z=0,rz=0;
 F reverse;
 Grams(int sid,State&state,Candidate&c,List&out):srcw(model.text[sid]),sid(sid),state(state),pool(c),out(out),nsrc(srcw.size()),ncand(c.hyps.size()){}
 void describe(int id){
   auto&c=pool.hyps[id];auto&t=c.text;auto&v=info[id];v.resize(t.size());
   auto&d=out.cands[id];d.rev=d.rclass=0;
   int p=model.lm.start(),r=model.clm.start(),q=back.start(),a=bcls.start();
   for(int k=0;k<t.size();k++){
     int m=t.size()-1-k,g=t[k],w=t[m];
     v[k].x[0]=state.word.step(p,g);v[k].x[1]=state.cls.step(r,ec[g])+eadd[g];
     d.rev+=v[m].x[2]=state.bw.step(q,w);d.rclass+=v[m].x[3]=state.bc.step(a,ec[w])+eadd[w];
   }
   d.rev+=state.bw.step(q,EOS);d.rclass+=state.bc.step(a,EOS);
   d.model=c.score;reverse.push_back(d.model+.27f*(d.rev-c.f.x[LMw])+.16f*(d.rclass-c.f.x[LMc]));
   top=max(top,d.model);rtop=max(rtop,reverse.back());
   int offset=0,block=0;
   for(auto [b,len,rank]:c.trace){
     block++;if(rank==255){offset++;continue;}
     U k=0;for(int i=b;i<b+len;i++)k=append(k,srcw[i]);
     auto&h=model.rows.at(k)[rank];
     for(int j=0;j<h.len;j++,offset++){
        assert(t[offset]==h.p[j]);
        auto&tok=v[offset];auto x=tok.x;tok.block=block;
        x[4]=logf(1+h.count);x[5]=h.dir;x[6]=h.inv;
        x[7]=h.ld/h.len;x[8]=h.li/len;x[9]=len;x[10]=h.len-len;
        int mask=(h.links>>(8*j))&255;
        int sw=0,tw=t[offset];
        if(mask){
          int i=tok.anchor=b+__builtin_ctz(mask);sw=srcw[i];LexCtx::Sc y=LexCtx::result[sid][i].get(tw);
          x[11]=y.forest;x[12]=y.near;x[13]=y.far;
          x[14]=Joint::db.lookup(sw,tw).reliability;
        }
        x[15]=mask?1.f:0.f;
        auto pr=lex.at(sw,tw);
        x[16]=logf(.000002f+pr.e);x[17]=logf(.000002f+pr.f);
     }
   }
 }
 // The unit is the r-th occurrence of an n-gram (for BLEU clipping).
 template<class Func> void visit(const V&t,Func fn){
   // most n-grams occur only once; count repetitions locally
   U keys[1024]={};int num[1024];unordered_map<U,int,Hasher> more;
   for(int i=0;i<t.size();i++){
     U h=0;
     for(int j=i;j<min<int>(t.size(),i+4);j++){
       h=append(h,t[j]);int r;
       if(t.size()<180){int k=mix(h)&1023;while(keys[k]&&keys[k]!=h)k=(k+1)&1023;
         if(!keys[k]){num[k]=0;keys[k]=h;}r=++num[k];
       }else r=++more[h];
       U key=h^(0x9e3779b97987fe11ull*(r-1));fn(key,h,i,j-i+1,r);
     }
   }
 }
 void run(){
   state.retrieve.get(srcw);
   info.resize(ncand);out.cands.resize(ncand);index.reserve(600);
   for(int i=0;i<ncand;i++)describe(i);
   for(int i=0;i<ncand;i++){
     auto&d=out.cands[i];auto&t=pool.hyps[i].text;
     float p=expf((d.model-top)*.75f),p2=expf((reverse[i]-rtop)*.80f);z+=p;rz+=p2;
     d.grams.reserve(t.size()*4);
     visit(t,[&](U key,U h,int l,int k,int r){
       auto [it,b]=index.emplace(key,index.size());int q=it->second;
       if(b)votes.push_back({h,k,r,i,l});
       auto&v=votes[q];v.ct++;v.smax+=p;v.rb+=p2;v.best=max(v.best,d.model);v.reverse=max(v.reverse,reverse[i]);d.grams.push_back(q);
     });
   }
   for(auto&t:pool.samples)visit(t,[&](U key,U,int,int,int){auto it=index.find(key);if(it!=index.end())votes[it->second].samples++;});
   out.rows.resize(votes.size());
   if(!devref.empty()){
     out.rlen=devref[sid].size();
     visit(devref[sid],[&](U key,U,int,int,int){auto it=index.find(key);if(it!=index.end())out.rows[it->second].label=1;});
   }
   unordered_map<int,array<float,4>> support;
   for(auto&v:votes){
     v.post=float(v.samples)/pool.samples.size();v.smax/=z;v.rb/=rz;
     if(v.order==1&&v.ordinal==1){
       int w=v.h;float best=-15,sum=0,ct=0;
       for(int i=0;i<nsrc;i++){
         int s=srcw[i];float p=lex.at(s,w).e;
         if(p<.00001f)continue;
         auto r=LexCtx::result[sid][i].get(w);
         float q=logf(p)+.59f*r.forest+.30f*r.near+.20f*r.far;
         best=max(best,q);sum+=expf(q);ct+=p;
       }
       support[w]={best,logf(.00001f+sum),logf(.00001f+ct),v.post};
     }
   }
   for(int i=0;i<ncand;i++){
     auto&t=pool.hyps[i].text;
     for(int k=0;k<t.size();k++){
       auto x=info[i][k].x;int w=t[k];auto&y=support.at(w);
       x[18]=logf(1+tgt.freq[w]);x[19]=y[0];x[20]=y[1];x[21]=y[2];x[22]=y[3];
       x[23]=logf((Joint::db.lookup(0,w).count+.4f)/(tgt.freq[w]+1));
     }
   }
   for(int i=0;i<votes.size();i++)make(i);
   for(int i=0;i<ncand;i++)out.cands[i].t=move(pool.hyps[i].text);
 }
 void make(int i){
    auto&v=votes[i];auto&row=out.rows[i];row.order=v.order;row.post=v.post;
    B* ptr=row.x;auto add=[&](float x,float scale=1.f,float offset=0.f){*ptr++=B(clamp(int((x-offset)*scale+.5f),0,255));};
    auto&t=pool.hyps[v.hyp].text;int n=t.size(),k=v.order,l=v.left,r=l+k;
    add(k);add(v.ordinal);add(l);add(n-r);add(nsrc);add(n);add(float(n)/max(1,nsrc),100);add(v.hyp);
    add(v.post,250);add(v.smax,250);add(v.rb,250);add(float(v.ct)/ncand,250);add(top-v.best,20);add(rtop-v.reverse,20);
    int count=ret.count(v.h);add(logf(count+1),18);add(count);
    auto it=state.retrieve.hits.find(v.h);Hits hit{};if(it!=state.retrieve.hits.end())hit=it->second;
    add(hit.mx,250);add(hit.mass,250);add(hit.ct);
    float p0=0,p1=0,m0=0,m1=0;
    int q=0,b=0;
    float low[K],high[K],sum[K]={};
    fill(low,low+K,1e6);fill(high,high+K,-1e6);
    int start=nsrc,stop=-1,first=-1,last=-1,invs=0;int numerals=0,punc=0;
    auto&tokens=info[v.hyp];
    for(int j=l;j<r;j++){
      int w=t[j];float a=state.word.step(q,w),e=state.cls.step(b,ec[w])+eadd[w];
      p0+=a;p1+=e;if(j!=l){m0+=a;m1+=e;}
      for(int y=0;y<K;y++){float z=tokens[j].x[y];low[y]=min(low[y],z);high[y]=max(high[y],z);sum[y]+=z;}
      int i=tokens[j].anchor;
      if(i>=0){if(first==-1)first=i;invs+=i<last;last=i;start=min(start,i);stop=max(stop,i);}
      unsigned char c=tgt.names[w][0];punc+=ispunct(c)?1:0;numerals+=isdigit(c)?1:0;
    }
    add(-p0/k,13);add(-p1/k,13);add(-m0,6);add(-m1,6);add(punc);add(numerals);
    add(first+1);add(start+1);add(nsrc-stop);add(stop-start+1);add(invs);add(tokens[r-1].block-tokens[l].block);
    static const float scales[K]={10,10,10,10,16,15,15,13,13,1,1,32,30,35,80,80,14,14,17,15,15,15,235,27};
    for(int j=0;j<K;j++){
       float of=(j<=3||j==5||j==6||j==7||j==8||j==16||j==17||j==19||j==20||j==21)?-13.f:(j==10?-8.f:j>=11&&j<=14?-3.3f:j==23?-8.f:0.f);
       add(sum[j]/k,scales[j],of);add(low[j],scales[j],of);
    }
    for(int j:{0,2,4,9,11,13,18,19,22})add(high[j],scales[j],j==0||j==2||j==19?-12:j==11||j==13?-3:0);
    for(int j:{l,r-1}){
      auto&t=tokens[j];add(t.x[22],250);add(t.x[18],17);add(t.x[19],15,-13);add(t.x[11],43,-2.5f);
    }
    for(int j:{l-1,r}){
      if(j<0||j>=n){add(256);add(256);}else{add(tokens[j].x[22],250);add(-tokens[j].x[j==r?0:2],12);}
    }
    assert(ptr==row.x+D);
 }
};
void process(string path,string file,bool labeled){
 model.init(path);back.read("rwlm");bcls.read("rclm");lex.train(aligned());
 if(labeled)tgt.read(devref,"/data/dev/reference.en",0);
 ret.build();tick("retrieval ready");State st[4];for(auto&x:st)x.init();
 FILE*rd=fopen((file+".pool").c_str(),"rb"),*wr=fopen((file+".util").c_str(),"wb");dump(wr,int(model.text.size()));dump(wr,tgt.names.size());
 for(auto&w:tgt.names){dump(wr,(int)w.size());fwrite(w.data(),1,w.size(),wr);}
 long long n=0;
 for(int i=0;i<model.text.size();i+=200){
    int m=min(200,int(model.text.size())-i);vector<Candidate> pool(m);vector<List> out(m);
    for(auto&c:pool)c.read(rd);
    #pragma omp parallel for schedule(dynamic)
    for(int j=0;j<m;j++){Grams gr(i+j,st[omp_get_thread_num()],pool[j],out[j]);gr.run();}
    for(auto&z:out){z.write(wr);n+=z.rows.size();}
    if(!(i%1000))tick("features "+to_string(i+m));
 }
 fclose(rd);fclose(wr);tick(to_string(n)+" distinct ngrams");
}
}
int main(int argc,char**argv){omp_set_num_threads(4);setwts(argv[3]);Utility::process(argv[1],argv[2],argc>4);}
