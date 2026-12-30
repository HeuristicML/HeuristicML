#pragma once
#include "lexicon.h"

// General XML integer delta transform on canonical indented numeric fields.
struct Deltas {
    void apply(Bytes& b,bool inverse){
        static constexpr int M=1000000000;
        Bytes out;
        int last=0,k=0,n=b.size();
        for(int i=0;i+8<n;++i){
            if(b[i]!='\n'||b[i+1]!=' '||b[i+2]!=' '||b[i+3]!=' '||b[i+4]!=' '||b[i+5]!='<')continue;
            int j=i+6;while(j<n&&alpha(b[j]))++j;
            if(j+1>=n||b[j]!='>'||!digit(b[j+1]))continue;
            int f=++j;while(j<n&&digit(b[j]))++j;
            if(j>=n||b[j]!='<'||j-f>9||(b[f]=='0'&&j-f>1))continue;
            int v=0;for(int m=f;m<j;++m)v=v*10+b[m]-'0';
            int z=inverse?(v+last)%M:(v+M-last)%M;
            last=inverse?z:v;
            auto text=to_string(z);
            out.insert(out.end(),b.begin()+k,b.begin()+f);
            out.insert(out.end(),text.begin(),text.end());
            k=j;i=j-1;
        }
        if(k){out.insert(out.end(),b.begin()+k,b.end());b.swap(out);}
    }
};

// Factor common repeated delimiters and markup into literal control
// symbols, using only byte values absent from the input as free codes.
class Macros {
    static constexpr string_view pairs="[]{}'=";
    int pair[256]{};
    string rule[256];
    vector<u8> free;
    unordered_map<string,int> id;
    int match(const Bytes& b,int i){
        int n=b.size();
        if(b[i]=='&'){
            int j=i+1;while(j<n&&alpha(b[j]))++j;
            if(j-i>=3&&j-i<=12&&j<n&&b[j]==';')return j+1;
        }
        if(b[i]=='<'){
            if(i>=3&&b[i-1]==' '&&b[i-2]==' '&&b[i-3]=='\n'&&i+1<n&&alpha(b[i+1]))return i;
            int k=i;
            for(int s=i;s-i<65&&s<n&&b[s]=='<';){
                int j=s+1;if(j<n&&b[j]=='/')++j;
                if(j>=n||!alpha(b[j]))break;
                while(j<n&&alpha(b[j]))++j;
                if(j>=n||b[j]!='>'||j-i>=87)break;
                k=j+1;s=k;
                if(s<n&&b[s]=='\n'){
                    ++s;
                    int e=s;while(s<n&&b[s]==' ')++s;
                    if(s-e<4)break;
                }
            }
            return k;
        }
        return i;
    }
    void choose(const Bytes& b){
        int seen[256]{};for(int c:b)++seen[c];
        for(int i=31;i>=0;--i)if(!seen[i]&&(i<9||i>13))free.push_back(i);
        for(int x:pairs){
            if(free.empty())break;
            int c=free.back();free.pop_back();pair[x]=c+1;rule[c]=string(1,x);
        }
        unordered_map<string,int> freq;
        for(int i=0;i<(int)b.size();++i){
            int j=match(b,i);
            if(j>i){string s((char*)b.data()+i,j-i);++freq[s];i=j-1;}
        }
        vector<pair_type> v;
        for(auto& [s,f]:freq)if(f>=64)v.emplace_back(f*(s.size()-1),s);
        sort(v.rbegin(),v.rend());
        for(auto& [score,s]:v){
            if(free.empty())break;
            int c=free.back();free.pop_back();rule[c]=s;id[s]=c;
        }
    }
    using pair_type=std::pair<int,string>;
public:
    void apply(Coder& coder,Bytes& b){
        if(!coder.dec)choose(b);
        int p=0;for(int i=0;i<32;++i)if(rule[i].size())p|=1u<<i;
        p=coder.field(p);
        for(int i=0;i<32;++i)if((p>>i)&1){
            int n=coder.field(rule[i].size(),7);rule[i].resize(n);
            for(auto &x:rule[i])x=coder.field(x,8);
            if(n==1)pair[(u8)rule[i][0]]=i+1;
        }
        if(!coder.dec){
            Bytes z;z.reserve(b.size());
            for(int i=0;i<(int)b.size();++i){
                int c=b[i];
                if(pair[c]){
                    if(i+1<(int)b.size()&&b[i+1]==c){z.push_back(c);++i;}
                    else z.push_back(pair[c]-1);
                    continue;
                }
                int j=match(b,i);
                if(j>i){
                    string s((char*)b.data()+i,j-i);
                    auto it=id.find(s);
                    if(it!=id.end()){z.push_back(it->second);i=j-1;continue;}
                }
                z.push_back(c);
            }
            b.swap(z);
        }
    }
    void expand(Bytes& b){
        Bytes v;
        for(int x:b){
            if(rule[x].empty()){
                v.push_back(x);
                if(pair[x])v.push_back(x);
            }else v.insert(v.end(),rule[x].begin(),rule[x].end());
        }
        b.swap(v);
    }
};

// Consecutive XML fields containing an integer and a canonical UTC
// timestamp. Rank the pairs by their integer field, so the stamp is often
// predictable from a short extrapolation. Code both differences plus the
// permutation. Tokens for the removed fields are restored after decoding.
struct Calendar {
    struct Pair {i64 number,time;int rank;};
    vector<Pair> pairs;
    int marker=-1;
    static bool stamp(const u8* x,i64& seconds){
        using namespace chrono;
        auto field=[&](int i,int n){
            int a=0;
            while(n--){if(!digit(x[i]))return -1;a=10*a+x[i++]-'0';}return a;
        };
        if(x[4]!='-'||x[7]!='-'||x[10]!='T'||x[13]!=':'||x[16]!=':'||x[19]!='Z')return false;
        int y=field(0,4),m=field(5,2),d=field(8,2),h=field(11,2),s=field(14,2),t=field(17,2);
        if(y<1970||y>=2100||m<1||d<1||h<0||h>23||s<0||s>59||t<0||t>59)return false;
        year_month_day date=year(y)/m/d;
        if(!date.ok())return false;
        seconds=sys_days(date).time_since_epoch().count()*86400ll+3600*h+60*s+t;
        return true;
    }
    static string format(i64 seconds){
        using namespace chrono;
        year_month_day date=sys_days(days(seconds/86400));
        int t=seconds%86400;
        char buf[64];
        snprintf(buf,64,"%04d-%02u-%02uT%02d:%02d:%02dZ",int(date.year()),unsigned(date.month()),unsigned(date.day()),t/3600,t/60%60,t%60);
        return buf;
    }
    void scan(Bytes& b){
        int present[256]{};for(auto x:b)present[x]=1;
        for(int c=31;c>=14;--c)if(!present[c]){marker=c;break;}
        if(marker<0)return;
        int last=0,n=b.size();Bytes z;
        for(int i=1;i+20<n;++i){
            if(b[i-1]!='>'||!digit(b[i])||b[i]=='0')continue;
            int j=i;while(j<n&&digit(b[j]))++j;
            if(j-i>9||j+1>=n||b[j]!='<'||b[j+1]!='/')continue;
            int k=j+2;
            while(k<n&&alpha(b[k]))++k;
            if(k>=n||b[k++]!='>')continue;
            while(k<n&&(b[k]==' '||b[k]=='\n'))++k;
            if(k>=n||b[k++]!='<')continue;
            while(k<n&&alpha(b[k]))++k;
            if(k>=n||b[k++]!='>'||k+20>n)continue;
            i64 time;if(!stamp(b.data()+k,time))continue;
            i64 num=0;for(int r=i;r<j;++r)num=10*num+b[r]-'0';
            z.insert(z.end(),b.begin()+last,b.begin()+i);z.push_back(marker);
            z.insert(z.end(),b.begin()+j,b.begin()+k);z.push_back(marker);
            last=k+20;i=last-1;
            pairs.push_back({num,time,(int)pairs.size()});
        }
        if(pairs.size()>=32&&pairs.size()<65536){
            z.insert(z.end(),b.begin()+last,b.end());b.swap(z);
        }else pairs.clear();
    }
    struct Counts {int n[2];};
    Counts cnt[24][48][2]{};
    i64 number(Coder& coder,i64 v,int idx){
        auto bit=[&](int k,int j,int e){
            auto& c=cnt[idx][k][j];
            int p=(int)(((2LL*c.n[1]+1)<<21)/(c.n[0]+c.n[1]+1));
            int y=coder.bit(e,clamp(p,1,(1<<22)-1));
            ++c.n[y];return y;
        };
        i64 a=abs(v)+1;
        int k=0;
        while(bit(k,0,(a>>(k+1))!=0))++k;
        int sign=idx>=2&&k>0?bit(42,1,v<0):0;
        i64 value=1;
        for(int j=k-1;j>=0;--j)value=value*2+coder.bit((a>>j)&1,1<<21);
        return sign?1-value:value-1;
    }
    void code(Coder& coder,Bytes& b){
        if(!coder.dec)scan(b);
        int n=coder.field(pairs.size(),16);
        if(!n)return;
        marker=coder.field(marker,5);
        if(!coder.dec)sort(pairs.begin(),pairs.end(),[](auto x,auto y){return x.number<y.number;});
        else pairs.resize(n);
        i64 num=0,time=0;
        double rate=1;
        Permutation positions(n);
        for(int i=0;i<n;++i){
            auto& x=pairs[i];
            x.rank=positions.next(coder,x.rank);
            i64 diff=number(coder,x.number-num,int(i<n/4));
            int idx=2+min(18,logBucket((int)diff)/2);
            i64 expected=time+llround(rate*diff);
            i64 delta=number(coder,x.time-expected,idx);
            x.number=num+=diff;
            i64 t=x.time=expected+delta;
            if(i&&diff&&t>time)rate=.75*rate+.25*clamp(double(t-time)/diff,.02,128.0);
            time=t;
        }
        if(coder.dec)sort(pairs.begin(),pairs.end(),[](auto x,auto y){return x.rank<y.rank;});
        fprintf(stderr,"integer/time pairs: %d, cumulative bytes %ld\n",n,coder.used());
    }
    void restore(Bytes& b){
        if(pairs.empty())return;
        int j=0;Bytes out;
        for(auto x:b)if(x==marker){
            auto& p=pairs.at(j>>1);
            string s=j&1?format(p.time):to_string(p.number);
            out.insert(out.end(),s.begin(),s.end());++j;
        }else out.push_back(x);
        check(j==2*int(pairs.size()));b.swap(out);
    }
};
