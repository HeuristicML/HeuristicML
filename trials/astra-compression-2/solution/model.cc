// XML text compression by tokenization, conditional counting and statistical
// odds pooling. See encode.sh / decode.sh for the two entry points.
#include "transform.h"
#include "neighbors.h"
#include "order.h"
#include "relatives.h"
#include "cache.h"
#include "effects.h"
#include "ppm.h"
#include "odds.h"
#include "contexts.h"

#include "post.h"

constexpr int N=192, NC=64;
using V=Vec<N>;

struct Model {
    const Alphabet& alpha;
    Table map;
    vector<Recent> recent;
    Text text;
    Neighbors near;
    Topic topic;
    Relatives rel;
    Matcher match;
    Path path[NC];
    Hist prob[2][NC][256];
    Hist *hist[NC];
    AsyncPool<N,512> global;
    V prior{};
    Post<N> post;
    float factor;

    ppm::Automaton ppm,phrase;
    int row=0,group=0;
    bool same=true;
    int prevLcp=0,lcp=0;
    Model(const Alphabet& a,int bits):alpha(a),map(bits),recent(a.tree.size()),near(a),topic(a),rel(a),match(min(bits,24)),ppm(a,3270),phrase(a,1390){
        auto &r=a.tree[0];
        factor=1.f/(r.mass[0]+r.mass[1]);
        for(auto& plane:prob)for(auto &row:plane)for(int k=0;k<256;++k)row[k].init(k);
        for(int i=0;i<NC;++i)prior[i]=.014f;
        for(int i=0;i<12;++i)prior[i]=.12f;
        prior[96]=.65f;
        prior[105]=.4f;
        prior[108]=.2f;
        {for(float& v:prior.v)v*=.4f;prior[112]=.55f;}
        global.horizon=140000;global.ridge=260;
        global.init(prior);
    }
    // Walk the binary coding tree for one token. Each split is an
    // observation for the statistical models. Both directions see exactly
    // the same past tokens and the same current prefix at every split.
    int token(Coder& coder,int* data,int pos,int c){
        int* p=data+pos;
        int count=0;
        int letter=0;
        if(alpha.header){
            if(text.column==0&&row==alpha.first[group]){++group;same=false;}
            if(same)letter=data[text.prevStart+text.column];
        }
        int minchar=letter?max<int>('a',letter):(text.column?'\n':'a');
        u32 lower=alpha.sym[minchar].code;
        text.make(p,[&](u64 h){int i=count++;path[i].key=h;});
        if(alpha.header){
            // Lexicographic gap and word-family contexts
            int col=text.column;
            int gap=clamp(prevLcp-col,-4,4)+4;
            int q=letter?1+min(7,text.line-text.prevStart-1-col):0;
            int phase=same?0:1+min(6,col-lcp);
            int next=letter>='a'?data[text.prevStart+col+1]:0;
            int prior=letter&&col>0?data[text.prevStart+col-1]:0;
            auto& h=text.h;
            path[9].key=mix(gap,col,letter);path[10].key=mix(phase,h[1]);
            path[11].key=mix(phase,h[2]);path[14].key=mix(col,h[2]);
            path[16].key=mix(col,h[3]);path[25].key=mix(col,text.classes&255);
            path[31].key=mix(phase,h[3]);path[32].key=mix(phase,h[4]);
            path[34].key=mix(letter,h[1]);path[37].key=mix(col,min(gap,4),q);
            path[38].key=mix(q,letter);path[41].key=mix(phase,text.types&65535);
            path[42].key=mix(min(col,12),q,letter);path[43].key=mix(prior,next);
            path[44].key=mix(next,letter);path[45].key=mix(prior,h[1],q);
            path[46].key=mix(gap,letter);path[47].key=mix(phase,col,q);
            path[48].key=mix(phase,text.classes&4095);path[50].key=mix(q,h[1]);
            path[51].key=mix(phase,text.lineHead);path[52].key=mix(letter>0,h[3]);
            path[53].key=mix(letter>0,h[2]);path[54].key=mix(same,h[1]);
            path[57].key=mix(phase,prior,letter);path[60].key=mix(col,min(gap,4));
            path[61].key=mix(gap,q,letter);path[63].key=mix(col,same,h[1]);
        }
        for(int i=0;i<NC;++i)path[i].init(path[i].key+step*i,map);
        assert(count==NC);
        topic.begin(pos,p,text);
        near.begin(pos,p,text);
        match.begin(data,pos,text.h);
        for(Path& a:path)a.start(map,alpha);
        u32 guess=match.length?alpha.sym[data[match.ref]].code:0;
        float mstrength=logPos(1.f+match.length);
        u32 prefix=0;
        int node=alpha.root;
        ppm.begin();
        int low=0;
        for(int b=0;node>=0;++b){
            const auto &r=alpha.tree[node];
            auto &cache=recent[node];
            if(b&&b%3==0){
                low=0;int sub=prefix+(1u<<b);
                for(Path& a:path)if(!a.pure)map.prefetch(a.branch(sub));
                for(Path& a:path)if(!a.pure)a.set(map.fetch(a.branch(sub)));
            }
            // Empirical log-odds given each bit-history state. The first
            // nine contexts are suffix models. Include extra statistics
            // of agreement, runs and the longest matching order.
            int plane=int(r.kind==2);
            int depth=0;
            V x;
            for(int i=0;i<NC;++i){
                Path& a=path[i];
                int k=a.state(b,prefix,low);
                hist[i]=&prob[plane][i][k];
                x[i]=hist[i]->z;
                if(i<9&&k)depth=i;
            }
            for(int i=0;i<16;++i){
                Path& a=path[i<12?i:i+18];
                x[NC+i]=st.unanimous[*a.slot];
                x[NC+16+i]=a.repeat(b,prefix);
            }
            u32 v=guess>>(31-b);
            int m=match.length&&(v>>1)==prefix?((v&1)?1:-1):0;
            x[96]=m*mstrength;x[97]=m;x[98]=m*(match.length>=10);x[99]=m*(match.length>=32);
            x[100]=1;
            x[101]=x[depth];
            x[102]=x[64+depth];
            x[103]=x[80+depth];
            x[104]=depth?x[depth-1]:0;
            x[105]=r.z;
            int elapsed=pos-cache.time;
            cache.time=pos;
            float sf=powerE(-min(30.f,elapsed*(1.f/64))),lf=powerE(-min(30.f,elapsed*(1.f/1024)));
            for(int y=0;y<2;++y){cache.shortc[y]*=sf;cache.longc[y]*=lf;}
            auto odds=[&](const float* n,float h){return logPos((n[1]+r.mass[1]*factor*h)/(n[0]+r.mass[0]*factor*h));};
            x[106]=odds(cache.total,1000);
            x[107]=odds(cache.shortc,150);
            x[108]=odds(cache.longc,3600);
            x[109]=logPos((cache.longc[1]+.3f)/(cache.longc[0]+.3f));
            x[110]=m*b*.25f;
            bool closed=r.known[0]>=0&&r.known[1]>=0;
            int rem0=r.known[0]-int(cache.total[0]),rem1=r.known[1]-int(cache.total[1]);
            if(closed){
                x[111]=logPos((max(rem1,0)+.1f)/(max(rem0,0)+.1f))-r.z;
            }else x[111]=0;
            ppm::Result pred{};
            {
                float prior[2];
                for(int i=0;i<2;++i)prior[i]=.65f*(r.mass[i]*factor)+.25f/1024*cache.longc[i]+.10f/64*cache.shortc[i];
                pred=ppm.predict(b,prior);
            }
            x[112]=pred.kn;x[113]=pred.raw;
            x[114]=pred.low;x[115]=pred.big;
            x[116]=pred.det;
            x[117]=pred.det*logPos(1+pred.total);
            x[118]=max(-2.f,min(2.f,pred.kn));
            x[119]=max(-2.f,min(2.f,pred.low));
            x[120]=pred.total==1?pred.kn:0;
            x[121]=pred.types==1?pred.kn:0;
            x[122]=pred.types>2?pred.raw:0;
            x[123]=pred.kn*(b==0);
            x[124]=pred.kn*(r.kind==2);
            x[125]=pred.kn*(m!=0);
            x[126]=pred.kn*(match.length>=4);
            x[127]=pred.kn*(match.length>=9);
            topic.predict(x.v+128,node);
            rel.predict(x.v+144,node,pos);
            u32 lv=lower>>(31-b);
            bool known=alpha.header&&(lv>>1)==prefix&&((lv&1)!=0);
            if(alpha.header){
                int eq=(lv>>1)==prefix&&letter>='a';
                int more=text.line-text.prevStart-1-text.column;
                x[128]=eq;x[129]=eq*(float)min(10,text.column)*.25f;
                x[130]=eq*int(more<=1);x[131]=int(!letter);
                x[132]=x[0]*eq;x[133]=x[1]*eq;x[134]=x[2]*eq;x[135]=x[3]*eq;
                x[136]=x[112]*eq;x[137]=x[96]*eq;
                x[138]=eq*int(b>2);x[139]=int(letter=='\n');
                x[140]=eq*int(more==2);x[141]=eq*int(text.column<3);
                x[142]=eq*int(text.column==0);x[143]=float(b)*eq;
            }
            // Alternative language model for lexical continuations across
            // differences in markup, casing and embedded punctuation.
            if(r.kind==2){
                if(b==1){phrase.begin();phrase.advance(0,1);}
                float f[2];
                for(int i=0;i<2;++i)f[i]=r.mass[i]*factor*1.4f+cache.longc[i]*(.43f/1024);
                auto q=phrase.predict(b,f);
                x[176]=q.kn;x[177]=q.raw;x[178]=q.low;x[179]=q.big;
                x[180]=q.det;x[181]=q.det*logPos(1+q.total);
                x[182]=clamp(q.kn,-2.f,2.f);x[183]=q.kn*int(q.types==1);
                x[184]=q.kn*int(q.total==1);x[185]=q.kn*int(q.ord>pred.ord);
                x[186]=q.kn*int(p[-1]>=Dic);x[187]=q.kn*int(p[-1]==Cap);
                x[188]=q.kn*int(q.ord==1);x[189]=q.kn*int(q.ord==2);x[190]=q.kn*int(q.ord>2);
                x[191]=q.kn*int(q.ord>4);
            }else fill(x.v+176,x.v+192,0.f);
            near.predict(x,b,node);
            int order=min(7,depth);
            int part=m!=0?8+min(3,max(0,logBucket(match.length)-1)):order;
            int stage=b==0?0:r.kind==2?(b<5?1:b<10?2:3):b<4?4:5;
            int g=part*20+(stage<4?stage:(stage==4?0:4))*4+min(3,text.which);
            if(alpha.header)g=part*20+4*min(4,b)+int(same)+2*int((lv>>1)==prefix);
            float base=global.predict(x);
            Regime rec={p[-1],p[-2],u32(text.classes),u32(text.syn),u32(text.wordClass),text.brackets,
                         (u32)text.column,text.lastPunct,text.lineHead,match.length,pred.types,pred.total,depth,pred.ord,
                         b,node,r.size,stage,text.which,prefix,g,part};
            int pr=post.predict(x,rec,base);
            // A lexicographic constraint in the header, or completely
            // exhausted subtree in the body, can determine the direction.
            bool forced=((rem1==0)||(rem0==0));
            forced|=known;
            int y=forced?int(rem0==0||known):coder.bit(alpha.sym[c].bit(b),pr);
            assert(!forced||coder.dec||y==alpha.sym[c].bit(b));
            prefix=prefix*2+y;low=low*2+1+y;
            ppm.advance(b,y);
            if(r.kind==2)phrase.advance(b,y);
            node=r.child[y];
            cache.update(y);
            near.advance(b,y);
            if(!forced){
                post.update(y);
                global.add(x,y);
            }else post.skip();
            const u8* t=st.next[y];
            for(int i=0;i<NC;++i){
                u8& s=*path[i].slot;
                if(s)hist[i]->update(y);
                s=t[s];
            }
        }
        c=~node;
        if(alpha.header){
            same=same&&c==letter;
            lcp+=int(same);
            if(c=='\n'){++row;same=true;prevLcp=lcp;lcp=0;}
        }
        ppm.extend(c);
        if(!alpha.header&&(c>=Dic||c=='.'||c==','||c==':'||c=='\n'))phrase.extend(c);
        topic.observe(c);
        near.observe(c);
        rel.observe(c,pos,topic);
        for(Path& a:path)a.finish(map,c,alpha);
        text.update(c,pos,alpha.sym[c]);
        match.end(c,data);
        return c;
    }
};

void code(Coder& coder,Tokens& tokens,const Alphabet& a){
    int n=coder.field(tokens.size());check(n>=0&&n<=200000000);
    if(coder.dec)tokens.resize(n);
    if(n==0)return;
    if(a.root<0){fill(tokens.begin(),tokens.end(),~a.root);return;}
    tokens.insert(tokens.begin(),512,0);int* text=tokens.data()+512;
    // Budget at most 8 GiB for hashed histories and under 5 GiB for
    // suffix automata. Grow with stream length until the budget is full.
    int bits=clamp(64-__builtin_clzll((u64)n*(a.header?4u:24u)),18,27);
    auto model=make_unique<Model>(a,bits);
    long last=coder.used();
    for(int i=0;i<n;++i){
        text[i]=model->token(coder,text,i,text[i]);
        if((i+1)%(n>10000000?5000000:500000)==0||i+1==n){
            long total=coder.used();
            fprintf(stderr,"%d tokens  %ld bytes   chunk:%ld  %.2fs\n",i+1,total,total-last,timer());last=total;
        }
    }
    if(!a.header){model->ppm.report();model->phrase.report();}
    tokens.erase(tokens.begin(),tokens.begin()+512);
}
int main(int argc,char **argv){
    timer();check(argc==4);
    bool d=argv[1][0]=='d';
    Coder coder(d?argv[2]:argv[3],d);
    Bytes b;
    Tokens header,stream;
    Dictionary dict;
    if(!d)b=readAll(argv[2]);
    Deltas deltas;if(!d)deltas.apply(b,false);
    Organize org;org.order(coder,b);
    Calendar dates;dates.code(coder,b);
    Macros macro;macro.apply(coder,b);
    if(!d){dict.encode(b,header,stream);Bytes().swap(b);}
    Alphabet small;
    small.smallLetters();
    dict.boundaries(coder,small);
    code(coder,header,small);
    Alphabet alphabet;
    dict.describe(coder,header,stream,alphabet);
    code(coder,stream,alphabet);
    if(d){dict.decode(stream,b);macro.expand(b);dates.restore(b);org.restore(b);deltas.apply(b,true);writeAll(argv[3],b);}
}
