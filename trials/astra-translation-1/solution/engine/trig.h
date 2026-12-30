// Context likelihood ratios estimated from local n-grams and bag events.
struct Triggers {
 struct Hist {Bin a={};int n=0;};
 const Corpus& c;const Str& cls;
 Flat<U> ix;
 vector<Hist> hist;
 const Prob& p;
 Triggers(const Corpus& c,const Str& cls,const Prob& p):c(c),cls(cls),p(p){}
 template<typename Fn> void contexts(Pos r,Fn f)const{
  auto& s=r.l<c.src.size()?c.src[r.l]:c.test[r.l-c.src.size()];
  int i=r.i,n=s.size();
  auto get=[&](int j){return j<0?BOS:j>=n?EOS:s[j];};
  auto both=[&](L k,U x,U y){
   f((k<<48)+pairKey(x,y), (k<<48)+pairKey(cls[x],cls[y])+(1ULL<<63),int(k));
  };
  for(int u=0;u<=1;u++){
   int d=u?1:-1;
   both(u*4+1,get(i+d),0);
   both(u*4+2,get(i+2*d),0);
   both(u*4+3,get(i+d),get(i+2*d));
   both(u*4+4,get(i+3*d),0);
  }
  both(9,get(i-1),get(i+1));
  for(int j=max(i-9,0);j<=min(i+9,n-1);j++)if(abs(j-i)>=3)both(j<i?10:11,s[j],0);
 }
 void fit(const vector<Pos>& a){
  ix.init(a.size()*6);hist.resize(1);
  auto inc=[&](L key,U y){
   U& j=ix[key];if(!j){j=hist.size();hist.emplace_back();}
   auto& h=hist[j];h.a[y]++;h.n++;
  };
  for(auto r:a)contexts(r,[&](L u,L v,int k){inc(u,r.y);inc(v,r.y);});
 }
 Prob eval(Pos r)const{
  Prob q={},bag={};
  contexts(r,[&](L u,L v,int key){
   auto& w=hist[ix.get(u)];auto& h=hist[ix.get(v)];
   if(!w.n&&!h.n)return;
   float weight=0,aw=8,ac=14;
   switch(key){
    case 1:case 5:weight=.68;aw=5;ac=12;break;
    case 2:case 6:weight=.46;break;
    case 3:case 7:case 9:weight=.34;aw=4;ac=8;break;
    case 4:case 8:weight=.3;aw=12;ac=20;break;
    default:weight=.32;aw=25;ac=32;break;
   }
   for(int k=0;k<K;k++)if(p[k]>0){
    float a=(h.a[k]+ac*p[k])/(h.n+ac);
    float b=(w.a[k]+aw*(a*.72f+p[k]*.28f))/(w.n+aw);
    float z=weight*logf(min(50.f,(.83f*b+.17f*a)/p[k]));
    if(key>=10)bag[k]+=z;else q[k]+=z;
   }
  });
  for(int k=0;k<K;k++)q[k]+=clamp(bag[k],-1.2f,1.8f);
  return q;
 }
};
