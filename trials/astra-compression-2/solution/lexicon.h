#pragma once
#include "coding.h"
#include <unordered_map>
// A reversible tokenizer. There are no built-in lexical entries: learn the
// vocabulary from the file being encoded and send it in the archive.
inline bool digit(int c){return c>='0'&&c<='9';}
inline bool upper(int c){return c>='A'&&c<='Z';}
inline bool alpha(int c){return (c|32)>='a'&&(c|32)<='z';}
inline int small(int c){return alpha(c)?c|32:c;}
inline int shape(int c){
    if(c==' ')return 0;
    if(upper(c))return 1;
    if(alpha(c))return 2;
    if(c<32)return 3;
    if(digit(c))return 4;
    if(c>=128)return c>=192?6:5;
    if(c=='['||c=='('||c=='{'||c=='<')return 7;
    if(c==']'||c==')'||c=='}'||c=='>')return 8;
    if(c=='\''||c=='"')return 9;
    if(c=='.'||c==','||c==':'||c==';'||c=='!'||c=='?')return 10;
    if(c=='='||c=='|'||c=='&')return 11;
    return 12;
}
inline int logBucket(int n){return 31-__builtin_clz(n+1);}

using Tokens=vector<int>;
constexpr int Cap=256,Caps=257,Lower=258, Join=259, Dic=260;
constexpr int Exact=12;
int quantCount(int n){return n<=Exact?n:Exact+1+int(2*log2(float(n)/Exact));}
int massFor(int q){return q<=Exact?q:int(Exact*exp2((q-Exact-.5)*.5)+.5);}

// Represent the alphabet as a binary tree. The weights give the
// tree shape, priors for the models and exact exhaustion counts on
// subtrees that include only low-frequency terms.
struct Alphabet {
    struct Token {
        u32 code=0; // MSB-first
        int len=0;
        int first=0;
        int quant=0;
        int nchar=0;
        int group=0;
        u32 front=0,back=0;
        int type=0;
        int bit(int depth)const{return (code>>(31-depth))&1;}
    };
    struct Node {
        int child[2]; // <0 = complemented symbol index
        int depth;
        int size;
        int kind; // which side of the literal/word boundary
        float mass[2];
        float z;
        int known[2];
    };
    vector<Node> tree;
    const vector<string>* words=nullptr;
    vector<Token> sym;
    int root=0, height=0;
    bool header=false;
    vector<int> first;
    int build(const vector<int>& a,const vector<i64>& w,int i,int j,int b,u32 code,int cut,int kind){
        height=max(height,b);
        if(i+1==j){
            sym[a[i]].len=b;
            sym[a[i]].code=code;
            return ~a[i];
        }
        check(b<30,"coding tree too deep");
        i64 mid=(w[i]+w[j])/2;
        int m=int(lower_bound(w.begin()+i+1,w.begin()+j,mid)-w.begin());
        if(m>=j||(m>i+1&&w[m]-mid>=mid-w[m-1]))--m;
        if(cut>i&&cut<j)m=cut;
        int maxSize=1<<(29-b);
        m=clamp(m,max(i+1,j-maxSize),min(j-1,i+maxSize));
        int id=tree.size();tree.push_back({});
        float left=w[m]-w[i],right=w[j]-w[m];
        int a0=build(a,w,i,m,b+1,code,-1,cut>0?1:kind);
        int a1=build(a,w,m,j,b+1,code+(1u<<(31-b)),-1,cut>0?2:kind);
        auto available=[&](int idx,int n){
            if(idx<0)return sym[~idx].quant<=Exact?n:-1;
            return tree[idx].known[0]>=0&&tree[idx].known[1]>=0?n:-1;
        };
        tree[id]={{a0,a1},b,j-i,kind,{left,right},logPos(right/left),{available(a0,left),available(a1,right)}};
        return id;
    }
    void reset(vector<int> order,int cut){
        vector<i64> w(1);
        for(auto c:order)w.push_back(w.back()+max(1,massFor(sym[c].quant)));
        tree.reserve(order.size());
        if(!order.empty())root=build(order,w,0,order.size(),0,0,cut,0);
    }
    void smallLetters(){
        header=true;
        sym.resize(Dic);
        vector<int> order={'\n'};
        for(int a='a';a<='z';++a)order.push_back(a);
        for(auto c:order){sym[c].type=shape(c);sym[c].quant=c=='\n'?20:16;}
        reset(order,-1);
    }
};

#include "classes.h"
struct Dictionary {
    static constexpr int levels=64;
    int marks[levels]{};
    int q[Dic]{};
    vector<string> words;
    // Consecutive ASCII words are separated by exactly one space by
    // default. Leave a literal space when that would be ambiguous.
    static int group(int c){return c>=Dic?0:c>=Cap?1:alpha(c)?2:3;}
    static bool space(int a,int b){
        int p=group(a),q=group(b);
        return (p==0||p==2)&&q<=2&&!(p==2&&q==2);
    }
    void spacesForward(Tokens& in){
        Tokens v;v.reserve(in.size());
        for(int i=0;i<(int)in.size();++i){
            int c=in[i],p=i?in[i-1]:' ';
            if(c==' '&&i+1<(int)in.size()&&space(p,in[i+1]))continue;
            if(space(p,c))v.push_back(Join);
            v.push_back(c);
        }
        in.swap(v);
    }
    void spacesBackward(Tokens& in){
        Tokens out;int p=' ';
        for(int c:in){
            if(c==Join){p=' ';continue;}
            if(space(p,c))out.push_back(' ');
            out.push_back(c);p=c;
        }
        in.swap(out);
    }
    int style(string& s){
        int n=0;
        bool cap=upper(s.front());
        for(auto& c:s){n+=upper(c);c=small(c);}
        return n==0?0:n==1&&cap?1:n==(int)s.size()?2:-1;
    }
    int endAt(const Bytes& b,int i){while(i<(int)b.size()&&alpha(b[i]))++i;return i;}
    void encode(const Bytes& input,Tokens& header,Tokens& out){
        int n=input.size();
        unordered_map<string,int> count;
        for(int i=0,j;i<n;i=j){
            if(!alpha(input[i])){j=i+1;continue;}
            j=endAt(input,i);
            string s(input.begin()+i,input.begin()+j);
            int k=style(s);
            if(k>=0)++count[s];
        }
        vector<pair<int,string>> lex;
        for(auto& [s,f]:count)lex.push_back({-quantCount(f),s});
        sort(lex.begin(),lex.end());
        if(lex.size()>1000000)lex.resize(1000000);
        count.clear();
        for(auto &[neg,s]:lex){
            ++marks[-neg];count[s]=Dic+words.size();words.push_back(s);
            header.insert(header.end(),s.begin(),s.end());header.push_back('\n');
        }
        for(int i=0,j;i<n;i=j){
            int c=input[i];
            if(!alpha(c)){
                j=i+1;out.push_back(c);continue;
            }
            j=endAt(input,i);
            string s(input.begin()+i,input.begin()+j);
            int kind=style(s);
            int id=kind<0?0:count[s];
            if(kind>0)out.push_back(kind==1?Cap:Caps);
            if(!id){
                if(kind>=0)out.insert(out.end(),s.begin(),s.end());
                else out.insert(out.end(),input.begin()+i,input.begin()+j);
            }else out.push_back(id);
        }
        spacesForward(out);
        for(auto x:out)if(x<Dic)++q[x];
        for(auto &n:q)n=quantCount(n);
    }
    void boundaries(Coder& coder,Alphabet& small){
        for(auto &m:marks){
            int l=coder.field(logBucket(m),5);m=(1<<l)-1+coder.field(m+1,l);
        }
        int f=0;
        for(int k=levels-1;k>0;--k)if(int n=marks[k]){
            small.first.push_back(f);f+=n;
        }
        small.first.push_back(f);
    }
    void describe(Coder& coder,const Tokens& header,const Tokens& data,Alphabet& alphabet){
        if(coder.dec){
            string s;
            for(auto c:header)if(c=='\n'){words.push_back(s);s.clear();}else s+=char(c);
        }
        for(int &n:q)n=coder.field(n,6);
        auto &sym=alphabet.sym;
        sym.resize(Dic+words.size());
        vector<int> order;
        for(int c=0;c<Dic;++c)if(q[c]){
            order.push_back(c);
            sym[c].quant=q[c];
            sym[c].type=c>=Cap?13:shape(c);
        }
        auto group=[](int c){
            return c>=Cap?0:c==' '||c=='\n'?1:alpha(c)?4:digit(c)?3:c<128?2:5;
        };
        stable_sort(order.begin(),order.end(),[&](int a,int b){return group(a)<group(b);});
        int cut=(int)order.size();
        int id=Dic;
        for(int k=levels-1;k>0;--k)for(int i=0;i<marks[k];++i){
            const string &s=words[id-Dic];
            auto &v=sym[id];
            v.quant=k;v.nchar=s.size();v.type=id-Dic<64?14:15;
            v.first=s.front();
            for(int j=0;j<min((int)s.size(),4);++j){v.front+=u32(s[j])<<(j*8);v.back+=u32(s[s.size()-1-j])<<(j*8);}
            order.push_back(id++);
        }
        Classes().process(coder,data,sym,order,cut);
        alphabet.reset(order,cut);
        alphabet.words=&words;
        fprintf(stderr,"alphabet: %d literal tokens, %ld words, height %d\n",cut,words.size(),alphabet.height);
    }
    void decode(Tokens& input,Bytes& out){
        spacesBackward(input);
        string s;
        for(size_t i=0;i<input.size();){
            int c=input[i++];
            if(c<Cap&&!alpha(c)){out.push_back(c);continue;}
            int kind=-1;
            if(c>=Cap&&c<Dic){kind=c==Cap?1:c==Caps?2:0;c=input.at(i++);}
            if(c<Dic){
                s.clear();s+=char(c);while(i<input.size()&&alpha(input[i]))s+=char(input[i++]);
            }else{ s=words.at(c-Dic); }
            if(kind==2)for(auto &v:s)v&=~32;
            if(kind==1)s.front()&=~32;
            out.insert(out.end(),s.begin(),s.end());
        }
    }
};
