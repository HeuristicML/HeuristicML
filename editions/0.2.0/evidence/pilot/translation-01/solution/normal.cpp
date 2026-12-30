#include "phrase.h"
// Learn German suffix alternations from their translation overlap, then try
// morphological backoff and compound decompositions, with bilingual support.
namespace Normalize {
string ascii(string s){
 string r;
 for(int i=0;i<s.size();i++){
  unsigned char c=s[i];
  if(c==0xc3&&i+1<s.size()){
   c=s[++i];if(c==0x9f){r+="ss";continue;}
   if(c>=0xa0&&c<=0xa5)c='a';else if(c>=0xa8&&c<=0xab)c='e';else if(c>=0xb2&&c<=0xb6)c='o';else if(c>=0xb9&&c<=0xbc)c='u';else if(c>=0xac&&c<=0xaf)c='i';
  }
  r+=c;
 }
 return r;
}
struct Lexeme {
 string text;
 float strength=0,match=0,good=0,multiple=0;
 vector<pair<int,float>> dict;
 void add(int w,float p){for(auto&x:dict)if(x.first==w){x.second+=p;return;}dict.emplace_back(w,p);}
};
vector<Lexeme> items;
vector<string> english;
float similarity(const string&a,const string&b){
 if(a==b)return 1;
 int k=0;while(k<min(a.size(),b.size())&&a[k]==b[k])k++;
 if(k<3)return 0;
 return min(.96f,max(.0f,1.28f*k/max(a.size(),b.size())-.14f));
}
void build(vector<Sent>&all){
 items.resize(src.size());english.resize(tgt.size());for(int i=4;i<tgt.size();i++)english[i]=ascii(tgt.names[i]);
 for(int i=4;i<src.size();i++)items[i].text=ascii(src.names[i]);
 for(auto&q:all){
   V num(q.n);for(auto [x,y]:q.links)num[x]++;
   for(auto [i,j]:q.links){
     int k=(i*q.m+j)*2;float a=q.data[k]/255.f,b=q.data[k+1]/255.f;
     auto&l=items[q.s[i]];int y=q.t[j];float p=.16f+.24f*a+.6f*sqrtf(a*b);
     l.add(y,p);l.strength+=p;l.match+=p*similarity(l.text,english[y]);
     l.good+=a*b/(num[i]>.5f?num[i]:1);if(num[i]>1)l.multiple+=1.f/num[i];
   }
 }
 for(int w=4;w<src.size();w++){
    auto&l=items[w];sort(l.dict.begin(),l.dict.end(),[](auto a,auto b){return a.second>b.second;});if(l.dict.size()>12)l.dict.resize(12);
    l.good/=src.freq[w]+.15f;l.multiple/=src.freq[w]+.15f;l.match/=l.strength+.20f;
    for(auto&z:l.dict)z.second/=(l.strength+.3f);
 }
}
float share(const Lexeme&a,const Lexeme&b){
 float r=0;
 for(auto [x,p]:a.dict)for(auto [y,q]:b.dict){
   float f=x==y?1:similarity(english[x],english[y])*.84f;if(!f)continue;
   f*=min(1.f,sqrtf(2100.f/tgt.freq[x]));r=max(r,f*sqrtf(p*q));
 }
 return r;
}
struct Rule {float n=0,s=0,val=0;};
unordered_map<string,Rule> rules;
unordered_map<string,V> groups;
int common(const string&a,const string&b){int j=0;while(j<min(a.size(),b.size())&&a[j]==b[j])j++;return j;}
void affixes(){
 for(int i=4;i<src.size();i++)if(src.freq[i]){
   auto&s=items[i].text;for(int d=0;d<=min<int>(4,s.size()/2)&&s.size()-d>=3;d++)groups[s.substr(0,s.size()-d)].push_back(i);
 }
 for(auto&entry:groups){
   int k=entry.first.size();auto&v=entry.second;
   for(int i:v)for(int j:v)if(i!=j&&src.freq[i]>=2&&src.freq[j]>=2){
     auto&a=items[i],&b=items[j];if(common(a.text,b.text)!=k)continue;
     string x=a.text.substr(k),y=b.text.substr(k);
     auto&r=rules[x+":"+y];float p=share(a,b);
     r.n++;r.s+=min(1.f,1.95f*p);
   }
 }
 vector<pair<float,string>> top;
 for(auto&[s,r]:rules){
   r.val=(r.s+.25f)/(r.n+14)*powf(min(1.f,(r.s+.5f)/130),.31f);
   top.emplace_back(-r.val,s);
 }
 sort(top.begin(),top.end());for(int i=0;i<48;i++)cerr<<top[i].second<<"="<<-top[i].first<<" ";cerr<<endl;
}
struct Choice {
 int id=0;
 float raw=-1e4,val=-1e4,rule=0;
};
Choice variant(string text,bool component,int self=0){
 string s=ascii(text);Choice out;int l=s.size();
 auto add=[&](int i,float rule){
   int f=src.freq[i];if(f<=0||self==i)return;
   auto&v=items[i];float merit=v.good*.64f+.6f*v.match-.5f*v.multiple;
   float g=logf(f+.5f);float a=rule==1?0:1.20f*logf(rule+.005f)-.49f;
   if(self&&f>3)merit+=share(items[self],v);
   float score=merit+.38f*min(g,5.f)+a;
   if(component){
    score=merit*.67f+.90f*min(g,5.f)-.75f*max(0.f,g-6.f)+a;
    if(l==3)score-=1.63f;else if(l==4)score-=.59f;
    if(rule<1.f)score-=.54f+.56f*max(0,6-l);
   }
   if(score>out.val)out=Choice{i,g,score,rule};
 };
 int orig=src.find(text);if(orig&&src.freq[orig]&&orig!=self){add(orig,1.f);if(!component||src.freq[orig]>=4)return out;}
 if(l<=3)return out;
 for(int d=0;d<=min<int>(4,l/2)&&l-d>=3;d++){
   string p=s.substr(0,l-d);auto it=groups.find(p);if(it==groups.end())continue;
   for(int j:it->second){
     auto&x=items[j].text;if(common(x,s)!=p.size())continue;
     auto r=rules.find(s.substr(p.size())+":"+x.substr(p.size()));
     float val=x==s?.81f:r==rules.end()?0:r->second.val;
     if(val>.095f)add(j,val);
   }
 }
 return out;
}
string apply(int i,V&parts,const vector<Sent>&all,const vector<V>&occ){
 auto&s=src.names[i];auto&a=items[i];int n=s.size(),freq=src.freq[i];
 if(n<4||n>=66||freq>110||a.text.size()<4)return "";
 for(unsigned char c:s)if(!isalpha(c)&&c!='-'&&c<128&&!isdigit(c))return "";
 bool xy=s.find('-')!=string::npos;
 float cognate=a.match;int tw=tgt.find(s);if(tw)cognate=max(cognate,.84f);
 if(cognate>.61f)return "";
 Choice other=variant(s,false,i);
 float morph=other.val;
 float exact=logf(.5f+freq)+.9f*a.good-.68f*a.multiple+2.6f*cognate;
 bool backoff=(freq==0&&morph>-.50f)||(freq<=1&&a.good<.35f&&morph>1.10f&&other.rule>.30f);
 if(backoff)exact=max(exact,morph+1.45f);
 struct Path {float p=-1.e8;V v;};Path best[67][5];best[0][0].p=0;
 for(int u=0;u<n;u++){
   bool valid=false;for(int k=0;k<4;k++)valid|=best[u][k].p>-1.e7;if(!valid)continue;
   int b=u+(s[u]=='-');if(b==n)continue;
   for(int e=b+1;e<=n;e++){
     if(s[e-1]=='-'||e==n&&!u)break;
     if(e<n&&(s[e]&192)==128)continue;
     bool sep=(u==0||b>u)&&(e==n||s[e]=='-');
     if(!sep&&(e-b<3||e<n&&n-e<3))continue;
     if(e<n&&s[e]=='-'&&e==n-1)continue;
     string x=s.substr(b,e-b);Choice c=variant(x,true);
     if(!c.id)continue;
     int f=src.freq[c.id];float y=c.val;
     if(sep)y=max(y,.35f)+1.68f;
     if(freq){
       auto&l=items[c.id];float overlap=0;
       for(int idx:occ[i]){
         float mx=0;for(auto [w,p]:l.dict)for(int g:en[idx])if(w==g)mx=max(mx,min(1.f,1.75f*p)*min(1.f,1150.f/tgt.freq[w]));
         overlap+=mx;
       }
       y+=3.88f*overlap/freq;
     }
     if(!sep&&e-b<4&&f<5)y-=1.f;
     if(!sep&&f>4000)y-=1.8f;
     for(int k=0;k<4;k++)if(y+best[u][k].p>best[e][k+1].p){best[e][k+1]=best[u][k];best[e][k+1].p+=y;best[e][k+1].v.push_back(c.id);}
   }
 }
 float high=exact;
 for(int k=2;k<=4;k++){
   float z=best[n][k].p/k-2.58f-.66f*(k-2)+clamp((a.text.size()/float(k)-5)*.26f,-.7f,.55f);
   if(z>high)high=z,parts=best[n][k].v;
 }
 if(parts.size())return "split";
 if(backoff){parts={other.id};return "morph";}
 return "";
}
void normalize(string path,const char* other){
 readtrain();vector<V> in;readin(in,path);if(other)readin(in,other);
 auto all=aligned();build(all);affixes();tick("suffix rules");
 vector<V> occ(src.size());for(int i=0;i<de.size();i++)for(int w:de[i])occ[w].push_back(i);
 V counts(src.size());for(auto&v:in)for(int w:v)counts[w]++;
 ofstream fo("normalize.map"),detail("seg.txt");map<string,pair<int,int>> report;
 vector<V> replacements(src.size());
 for(int i=4;i<src.size();i++){
    auto&words=replacements[i];string r=apply(i,words,all,occ);if(!words.size())continue;
    auto&b=report[r+(src.freq[i]?"_in":"_oov")];b.first+=src.freq[i];b.second+=counts[i];
    fo<<src.names[i];for(int j:words)fo<<" "<<src.names[j];fo<<"\n";
    if(counts[i]){detail<<src.freq[i]<<' '<<src.names[i]<<" ->";for(int j:words)detail<<" "<<src.names[j]<<"("<<src.freq[j]<<")";detail<<"\n";}
 }
 for(auto [x,b]:report)cerr<<x<<" "<<b.first<<" train "<<b.second<<" input\n";
 int mx=0;for(auto&v:de){int n=0;for(int w:v)n+=max(1,int(replacements[w].size()));mx=max(mx,n);}cerr<<"max "<<mx<<endl;tick("normalized");
}
}
int main(int argc,char**argv){omp_set_num_threads(4);Normalize::normalize(argv[1],argc>2?argv[2]:nullptr);}
