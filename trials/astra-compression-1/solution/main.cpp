// Lossless XML/text compression. The encoder and decoder execute the
// same prediction and estimation program. Within that program the only
// use of a not-yet-coded bit is as the encoder input to Coder::bit.
#include "xml.h"
#include "trans.h"
#include "text.h"
#include "calibrate.h"
#include "recent.h"
#include "pipeline.h"
#include <chrono>

struct Model {
    Pipeline ppm;
    WordCache cache;
    Lex lex;
    Recent rec;
    static constexpr int M=Text::M, S=32;
    static constexpr int N=M+S+8+WordCache::F+Lex::F+Recent::F+PPM::F;
    using Reg=Pool<N>;
    Maps m;
    Text text;
    Slot a[M];
    Prob state[2][M][256];
    Reg pools[8][6][14];
    Reg::Parent parents[8][6];
    Cal cal;
    u32 rng=1;
    // Destroy the queues first so all pending work has been joined
    // before releasing any statistical accumulators.
    Queue worker[max(1,THREADS)];
    Model(int bits):m(bits),text(bits){
        for(auto &t:pools)for(int g=0;g<6;g++)for(auto&u:t[g])u.init(g);
    }
    void change(int pre){
        for(Slot &r:a)r.change(m,pre);
    }
    // Stratification of the statistical pooling by byte prefix,
    // suffix order, and the character/lexical regime.
    int prefixGroup(int j,int pre) const{
        if(j<2)return j;
        if(pre>>(j-1)&1)return pre>>(j-2)&1?2:3;
        if(j==2)return 4;
        int bc=pre>>(j-3)&7;
        return bc==3?5:bc==1?6:7;
    }
    int regime() const{
        int lc=text.classes&15;
        if(lc==1){
            int wc=cache.cs[0][0].n+cache.cs[0][1].n;
            return !wc?8:wc<10?9:0;
        }
        if(lc==4){
            int b=(text.classes>>4)&15;
            return b==6?1:b==1?10:11;
        }
        if(lc==15&&(text.bytes&255)>3)return 12;
        if(lc==7&&cache.cap)return 13;
        return lc==3?2:lc==6?3:lc==7?4:lc==15?5:lc==8?6:7;
    }
    u8 process(Coder &coder,const u8 *s,int i){
        ppm.begin(s,i);
        text.load(s,i,m,a);
        cache.start(i);
        lex.start(text);
        rec.start();
        alignas(64) float x[Reg::D]{};
        float pure[M];
        Prob *p[M];
        int pre=1,u=1;
        for(int j=0;j<8;j++){
            if(j&&alphabet.leaf[pre]>=0){pre=256+alphabet.leaf[pre];break;}
            if(j==4){change(pre);u=1;}
            int ord=0;
            #pragma GCC unroll 4
            for(int k=0;k<M;k++){
                int q=a[k].get(u);
                int ctx=a[k].ctx;
                p[k]=&state[ctx][k][q];
                x[k]=p[k]->logodds()*float(q!=0);
                pure[k]=fsm.pure[q];
                if(k<S)x[M+k]=pure[k];
                if(k<Text::O&&q)ord=k;
            }
            const Match &mt=text.match;
            int pred=mt.vote(pre,j);
            if(pred&&mt.length>=11)ord=8+(mt.length>=17);
            float *fx=x+M+S;
            fx[0]=1;fx[1]=pred;
            fx[2]=pred*tbl.l[min(mt.length,65535)];
            fx[3]=(mt.length>=8?pred:0);
            for(int k=0;k<4;k++){
                const Slot &r=a[1+2*k];
                fx[4+k]=r.vote(pre,j)*tbl.l[2*r.h->run];
            }
            cache.features(fx+8);
            lex.features(fx+8+WordCache::F,j,pre);
            rec.features(fx+8+WordCache::F+Lex::F,pre,text,lex,cache);
            if(!j)ppm.sync(i);
            ppm.scores(pre,x+N-PPM::F);

            int group=ord<2?0:ord<4?1:ord<6?2:ord<7?3:ord<9?4:5;
            int jp=prefixGroup(j,pre);
            Reg &reg=pools[jp][group][regime()];
            float z=reg.score(x);
            float prob=cal.estimate<M>(z,j,pre,group,text.classes,text.bytes&255,x[N-PPM::F],pure);
            int y=coder.bit((s[i]>>(7-j))&1,prob);

            if(j==3){
                int nibble=2*pre+y;
                for(Slot &r:a)if(r.visits>=2)m.tails.pre(Maps::extended(r.key,nibble));
            }
            cal.update(y);
            reg.observe(x,y,z,parents[jp][group],worker[(jp+group)%max(1,THREADS)]);
            rng=rng*1664525+1013904223;
            auto op=fsm.ops(y,rng);
            #pragma GCC unroll 4
            for(int k=0;k<M;k++){
                p[k]->update(y);
                a[k].update(op,u);
            }
            cache.update(y);
            lex.step(y);
            pre=pre*2+y;
            u=u*2+y;
        }
        int out=alphabet.dec[pre-256];
        cache.finish(out);
        rec.finish(out);
        lex.finish(out);
        for(Slot&r:a)r.h->add(pre-256);
        return pre-256;
    }
};

int main(int argc,char **argv){
    if(argc<4)return 1;
    auto start=chrono::steady_clock::now();
    auto elapsed=[&]{return chrono::duration<double>(chrono::steady_clock::now()-start).count();};
    bool enc=argv[1][0]=='e';
    FILE *in=fopen(argv[2],"rb"),*out=fopen(argv[3],"wb");
    if(!in||!out)return 2;
    Coder coder(enc?out:in,enc);
    Bytes s;Transform transform;Xml xml;
    u32 raw=0,n=0;
    if(enc){
        fseek(in,0,SEEK_END);raw=ftell(in);rewind(in);
        Bytes data(raw);
        if(fread(data.data(),1,raw,in)!=raw)return 3;
        s=transform.encode(xml.encode(data));
        assert(xml.decode(transform.decode(s))==data);
        n=u32(s.size());
        for(int j=0;j<4;j++)coder.put(raw>>(8*j));
        for(int j=0;j<4;j++)coder.put(n>>(8*j));
    }else{
        for(int j=0;j<4;j++)raw|=coder.get()<<(8*j);
        for(int j=0;j<4;j++)n|=coder.get()<<(8*j);
        s.resize(n);
    }
    int bits=clamp(ilog(raw)+1,18,27);
    auto model=make_unique<Model>(bits);
    coder.start();xml.order.io(coder);alphabet.io(coder,s);
    for(u32 i=0;i<n;i++){
        s[i]=model->process(coder,s.data(),i);
        if(i%1000000==999999)fprintf(stderr,"%.1f s %u/%u transformed\n",elapsed(),i+1,n);
    }
    model.reset();
    coder.end();
    if(!enc){
        for(auto&c:s)c=alphabet.dec[c];
        s=xml.decode(transform.decode(s));
        if(s.size()!=raw||fwrite(s.data(),1,raw,out)!=raw)return 4;
    }
    fprintf(stderr,"%.2f s: %u bytes, %zu coded %.6f bpb\n",elapsed(),raw,coder.size,8.0*coder.size/(raw?raw:1));
    fclose(in);return fclose(out)!=0;
}
