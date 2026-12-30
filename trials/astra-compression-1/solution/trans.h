#pragma once
#include "common.h"
#include <string>
#include <unordered_map>

// Code words use the top half of the byte alphabet. Low digits terminate
// the word, middle digits indicate two bytes left, high digits extend it.
static constexpr int END=192, MID=240;
static constexpr int TERM=END-128, DUAL=MID-END, MANY=256-MID;

struct Transform {
    enum { ESC=1,CAP,UP,NOSPACE };
    static inline bool lower(int c){return c>='a'&&c<='z';}
    static inline bool upper(int c){return c>='A'&&c<='Z';}
    static int token(const Bytes &s,int i,string &w){
        w.clear();int flag=0,n=int(s.size());
        if(i<n&&upper(s[i])){
            flag=CAP;
            w+=s[i++]|32;
            if(i<n&&upper(s[i])){
                do w+=s[i++]|32;while(i<n&&upper(s[i]));
                return UP;
            }
        }
        while(i<n&&lower(s[i]))w+=s[i++];
        return flag;
    }
    static void code(Bytes &s,int j){
        if(j>=TERM){
            int k=j/TERM-1;
            if(k>=DUAL){
                int q=k/DUAL-1,z=0; u32 t[8];
                while(q>=MANY){t[z++]=q%MANY;q=q/MANY-1;}
                s.push_back(MID+q);
                while(z)s.push_back(MID+t[--z]);
            }
            s.push_back(END+k%DUAL);
        }
        s.push_back(128+j%TERM);
    }
    static int readcode(const Bytes &s,size_t&i){
        int j=0;
        while(s[i]>=MID)j=j*MANY+(s[i++]-MID)+1;
        if(s[i]>=END)j=j*DUAL+(s[i++]-END)+1;
        return j*TERM+s[i++]-128;
    }
    Bytes encode(const Bytes &s){
        Bytes a;string w;
        unordered_map<string,int> freq;
        int n=int(s.size());
        for(int i=0;i<n;){
            token(s,i,w);
            if(w.size()>=1&&w.size()<=48)++freq[w];
            i+=max(1,int(w.size()));
        }
        // Learn a dictionary from scratch, sorted in frequency tiers.
        vector<pair<int,string>> words;
        for(const auto&r:freq)if(r.second>=30)words.emplace_back(-r.second,r.first);
        sort(words.begin(),words.end());
        int m=int(words.size());
        for(int i=0,t=TERM;i<m;){
            int j=min(t,m);
            sort(words.begin()+i,words.begin()+j,[](auto&x,auto&y){return x.second<y.second;});
            i=j;t+=max(TERM,t/2);
        }
        freq.clear();
        for(auto&r:words){
            int id=int(freq.size());freq.emplace(r.second,id);
            a.insert(a.end(),r.second.begin(),r.second.end());a.push_back('\n');
        }
        a.push_back(0);
        bool raw=false;
        for(int i=0;i<n;){
            int f=token(s,i,w);
            if(w.empty()){
                int c=s[i++];
                if((c>=1&&c<=NOSPACE)||c>=128)a.push_back(ESC);
                a.push_back(c);
                raw=false;
            }else{
                auto it=freq.find(w);
                if(raw&&!f)a.push_back(NOSPACE);
                if(f)a.push_back(f);
                raw=it==freq.end();
                if(raw)a.insert(a.end(),w.begin(),w.end());else code(a,it->second);
                i+=int(w.size());
            }
        }
        return a;
    }
    Bytes decode(const Bytes&a){
        size_t i=0;
        vector<string> dict;
        string w;
        while(a[i]){
            w.clear();while(a[i]!='\n')w+=a[i++];++i;
            dict.push_back(w);
        }
        ++i;
        Bytes s;
        while(i<a.size()){
            int c=a[i];
            if(c>=128||lower(c)||c==CAP||c==UP){
                int f=0;
                if(c==CAP||c==UP){ f=c;++i; }
                if(a[i]>=128)w=dict.at(readcode(a,i));
                else {w.clear();while(i<a.size()&&lower(a[i]))w+=a[i++];}
                for(int j=0;j<int(w.size());j++)s.push_back(w[j]-(f&&(j==0||f==UP)?32:0));
            }else{
                ++i;
                if(c!=NOSPACE)s.push_back(c==ESC?a[i++]:c);
            }
        }
        return s;
    }
};

// Partition the literal alphabet for the binary models. Make use of
// vacancies from case folding so space and case flags have short paths.
// Signal the set of used low symbols for early termination of unique paths.
struct Alphabet {
    int enc[256],dec[256],leaf[256];
    Alphabet(){
        for(int i=0;i<256;i++)enc[i]=i;
        for(int i=0;i<26;i++)swap(enc[i],enc[i+'A']);
        for(int i=0;i<26;i++)swap(enc['A'+i],enc[33+i]);
        for(int i=0;i<6;i++)swap(enc[26+i],enc[59+i]);
        swap(enc[2],enc[30]);swap(enc[3],enc[31]);
        swap(enc['['],enc[':']);swap(enc[']'],enc[';']);
        for(int i=0;i<256;i++)dec[enc[i]]=i;
    }
    void io(Coder&coder,Bytes&s){
        bool used[256]{};
        if(coder.enc)for(auto &b:s){b=enc[b];used[b]=true;}
        fill_n(leaf,256,-1);
        for(int c=0;c<256;c++){
            if(c>=128||coder.bit(used[c],.5f))
                for(int t=(c+256)>>1;t;t>>=1)leaf[t]=leaf[t]==-1?c:-2;
        }
    }
};
static Alphabet alphabet;
