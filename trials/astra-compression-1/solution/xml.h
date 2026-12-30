#pragma once
#include "common.h"
#include <string>
#include <map>
// Split off a skeleton and column streams from repeated XML elements.
// This isn't required to parse the file: unrecognized content simply
// remains in the skeleton. The replacement sites and column indexes
// are marked explicitly there for inversion, even with incomplete tags.
#include "reorder.h"
struct Xml {
    Reorder order;
    static constexpr int SEP=12;
    using I=long long;
    struct Field { int pos,end,type; };
    struct Info { int n=0,id=0,first=0,size=0,digits=0,inc=0; I last=0;bool delta=false; };
    static inline bool digit(int c){return c>='0'&&c<='9';}
    static inline bool name(int c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||digit(c)||c=='_';}
    static void append(Bytes&t,const string&v){t.insert(t.end(),v.begin(),v.end());}
    static void integer(Bytes&t,int x){while(x>=128){t.push_back(128+(x&127));x>>=7;}t.push_back(x);}
    static int number(const Bytes&t,int&i){int x=0,k=0;while(t[i]>=128){x+=(t[i++]&127)<<k;k+=7;}return x+(int(t[i++])<<k);}
    // Dictionary of repeated skeleton records
    static void pack(Bytes&t){
        Bytes a{t[0]};
        map<string,int> code;
        int prev=1,n=t.size();
        for(int i=1;i<n;i++)if(t[i]==SEP){
            int k=t[++i];if((k&64)||!k){
                string v(t.begin()+prev,t.begin()+i+1);
                auto [p,newkey]=code.emplace(v,int(code.size())+2);
                if(newkey){integer(a,1);integer(a,int(v.size()));append(a,v);}
                else integer(a,p->second);
                prev=i+1;
            }
        }
        assert(prev==n);
        integer(a,0);
        t.swap(a);
    }
    static Bytes unpack(const Bytes&x){
        if(!x[0])return x;
        Bytes a{x[0]};vector<string>d;
        int i=1;
        while(int k=number(x,i)){
            if(k==1){int n=number(x,i);d.emplace_back(x.begin()+i,x.begin()+i+n);i+=n;append(a,d.back());}
            else append(a,d[k-2]);
        }
        a.insert(a.end(),x.begin()+i,x.end());return a;
    }
    Bytes encode(const Bytes&s){
        Bytes out;
        auto raw=[&](){out.push_back(0);out.insert(out.end(),s.begin(),s.end());return move(out);};
        if(find(s.begin(),s.end(),SEP)!=s.end())return raw();
        int n=s.size();
        vector<Field> fields; vector<Info> groups;
        map<u64,int> names;
        vector<u64> stack{0};
        for(int i=0;i<n;){
            while(i<n&&s[i]!='<')i++;
            if(++i>=n)break;
            bool close=s[i]=='/';i+=close;
            u64 tag=0;
            while(i<n&&name(s[i]))tag=tag*311+s[i++];
            while(i<n&&s[i]!='>')i++;
            if(i==n)break;
            if(s[i-1]=='/'||!tag)continue;
            if(close){
                if(stack.size()>1)stack.pop_back();
                continue;
            }
            u64 key=join(tag,stack.back());
            stack.push_back(tag);
            int a=++i;while(i<n&&s[i]!='<')i++;
            if(i-a<=0||(i+1<n&&s[i+1]!='/'))continue;
            auto [it,add]=names.emplace(key,int(groups.size()));
            if(add){groups.emplace_back();groups.back().first=a;}
            int t=it->second;
            fields.push_back({a,i,t});
            auto &v=groups[t];v.n++;v.size+=i-a;
            if(i-a<=14&&(i-a==1||s[a]!='0')&&all_of(s.begin()+a,s.begin()+i,digit)){
                I x=0;for(int j=a;j<i;j++)x=x*10+s[j]-'0';
                v.inc+=x>v.last;v.last=x;++v.digits;
            }
        }
        vector<int> ids;int body=-1;
        for(int t=0;t<int(groups.size());t++){
            auto&v=groups[t];
            if(v.n>=5&&v.size>=32){
                ids.push_back(t);
                if(body==-1||groups[body].size<v.size)body=t;
            }
        }
        if(body<0||ids.size()>63)return raw();
        int title=-1;
        for(int t:ids){
            auto&v=groups[t];
            if(t!=body&&v.digits<v.n/2&&abs(v.n-groups[body].n)<=max(4,v.n/25)&&v.first<groups[body].first){
                title=t;break;
            }
        }
        int cnt=0;
        for(int t:ids)if(t!=body&&t!=title){
            auto&v=groups[t];v.id=++cnt;
            v.delta=v.digits==v.n&&v.inc>v.n*.8;v.last=0;
        }
        groups[body].id=++cnt;
        if(title>=0)groups[title].id=cnt;
        vector<Bytes> parts(cnt+1);
        out.push_back(cnt);
        int pos=0;vector<int> bounds{0};
        for(auto f:fields){
            auto&v=groups[f.type];int j=v.id;if(!j)continue;
            out.insert(out.end(),s.begin()+pos,s.begin()+f.pos);
            out.push_back(SEP);out.push_back(j+v.delta*128+64*(f.type==body));
            Bytes &p=parts[j];
            if(v.delta){
                I x=0;for(int k=f.pos;k<f.end;k++)x=x*10+s[k]-'0';
                append(p,to_string(x-v.last));v.last=x;
            }else p.insert(p.end(),s.begin()+f.pos,s.begin()+f.end);
            p.push_back(SEP);
            if(f.type==body)bounds.push_back(p.size());
            pos=f.end;
        }
        out.insert(out.end(),s.begin()+pos,s.end());out.push_back(SEP);out.push_back(0);
        if(bounds.back()!=int(parts[cnt].size()))bounds.push_back(parts[cnt].size());
        pack(out);
        order.sortpages(parts[cnt],bounds);
        for(int j=1;j<cnt;j++)out.insert(out.end(),parts[j].begin(),parts[j].end());
        auto v=parts[cnt].begin();
        if(order.perm.empty())out.insert(out.end(),v,parts[cnt].end());
        else for(int i:order.perm)out.insert(out.end(),v+bounds[i],v+bounds[i+1]);
        return out;
    }
    Bytes decode(const Bytes&x){
        Bytes t=unpack(x);
        int cnt=t[0];if(!cnt)return Bytes(t.begin()+1,t.end());
        int n=t.size();int j=1;
        vector<int> nums(cnt+1),p(cnt+1);
        vector<I> ls(cnt+1);
        vector<int> rows(1),begin;
        while(j<n)if(t[j++]==SEP){
            int k=t[j++];if(!k)break;
            nums[k&63]++;
            if((k&63)==cnt){rows.back()++;if(k&64)rows.push_back(0);}
        }
        if(!rows.back())rows.pop_back();
        begin.resize(rows.size());
        for(int i=1;i<=cnt;i++){
            p[i]=j;
            if(i==cnt&&!order.perm.empty()){
                assert(order.perm.size()==rows.size());
                for(int r:order.perm){
                    begin[r]=j;
                    while(rows[r])if(t[j++]==SEP)rows[r]--;
                }
            }else while(nums[i]){if(t[j++]==SEP)nums[i]--;}
        }
        assert(j==n);
        int row=0;
        if(!order.perm.empty())p[cnt]=begin[0];
        Bytes s;
        for(int i=1;i<n;){
            int c=t[i++];
            if(c!=SEP){s.push_back(c);continue;}
            int b=t[i++];if(!b)break;
            int k=b&63,a=p[k],u=a;
            while(t[u]!=SEP)u++;
            if(b&128){
                ls[k]+=stoll(string(t.begin()+a,t.begin()+u));
                append(s,to_string(ls[k]));
            }else s.insert(s.end(),t.begin()+a,t.begin()+u);
            p[k]=u+1;
            if(!order.perm.empty()&&(b&64)&&++row<int(begin.size()))p[cnt]=begin[row];
        }
        return s;
    }
};
