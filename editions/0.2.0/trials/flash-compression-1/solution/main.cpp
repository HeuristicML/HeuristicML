#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <array>

using std::vector;

static const int MAXS = 2048; // logit fixed point: 256 = 1 nat

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static int16_t  logit8[256*256];
static int16_t  logit16[65536];
static uint16_t prob16_lut[1024*1024];
static uint16_t sigmoid_tab[2*MAXS+1];
static uint64_t c0rand[256];

static void init_tables() {
    double prior=0.02;
    const char* epr=getenv("CM_PRIOR");
    if (epr) prior=atof(epr);
    for (int n0=0;n0<256;n0++) for(int n1=0;n1<256;n1++) {
        double p = (n1 + prior) / (n0 + n1 + 2.0*prior);
        double l = std::log(p/(1.0-p));
        int v = (int)std::lround(l*256.0);
        if (v>32767) v=32767;
        if (v<-32768) v=-32768;
        logit8[(n0<<8)|n1] = (int16_t)v;
    }
    double prior2=0.1;
    const char* epr2=getenv("CM_PRIOR2");
    if (epr2) prior2=atof(epr2);
    for (int n0=0;n0<1024;n0++) for(int n1=0;n1<1024;n1++) {
        double p = (n1 + prior2) / (n0 + n1 + 2.0*prior2);
        int v = (int)std::lround(p*65535.0);
        if (v<0) v=0;
        if (v>65535) v=65535;
        prob16_lut[(n0<<10)|n1] = (uint16_t)v;
    }
    for (int i=0;i<65536;i++) {
        double p = (i + 0.5)/65536.0;
        double l = std::log(p/(1.0-p));
        int v = (int)std::lround(l*256.0);
        if (v>32767) v=32767;
        if (v<-32768) v=-32768;
        logit16[i] = (int16_t)v;
    }
    for (int s=-MAXS;s<=MAXS;s++) {
        double p = 1.0/(1.0+std::exp(-((double)s)/256.0));
        int v = (int)std::lround(p*65535.0);
        if (v<0) v=0;
        if (v>65535) v=65535;
        sigmoid_tab[s+MAXS] = (uint16_t)v;
    }
    for (int i=0;i<256;i++) {
        c0rand[i] = mix64(0x123456789abcdef0ULL ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL));
    }
}

static inline uint16_t sigmoid16(int s) {
    if (s < -MAXS) s = -MAXS;
    if (s >  MAXS) s =  MAXS;
    return sigmoid_tab[s+MAXS];
}

// ---------------- arithmetic coder ----------------
struct BitOut {
    vector<uint8_t> *out;
    uint8_t cur=0;
    int nb=0;
    explicit BitOut(vector<uint8_t>*o):out(o){}
    inline void put(int b) {
        cur = (uint8_t)((cur<<1) | (b&1));
        if (++nb == 8) { out->push_back(cur); cur=0; nb=0; }
    }
    void flush() {
        if (nb) { cur = (uint8_t)(cur << (8-nb)); out->push_back(cur); nb=0; cur=0; }
    }
};

struct BitIn {
    const uint8_t *p;
    size_t n, pos=0;
    int nb=0;
    uint8_t cur=0;
    BitIn(const uint8_t* pp,size_t nn):p(pp),n(nn){}
    inline int get() {
        if (nb==0) {
            if (pos<n) cur=p[pos++];
            else cur=0;
            nb=8;
        }
        int b=(cur>>7)&1;
        cur=(uint8_t)(cur<<1);
        nb--;
        return b;
    }
};

struct ArithEnc {
    uint32_t low=0, high=0xffffffffu;
    uint64_t pending=0;
    BitOut bio;
    explicit ArithEnc(vector<uint8_t>*o):bio(o){}
    inline void outbit_pending(int b) {
        bio.put(b);
        while (pending) { bio.put(b^1); pending--; }
    }
    inline void encode(int bit, uint32_t p1) {
        if (p1<1) p1=1;
        if (p1>65535) p1=65535;
        uint32_t p0=65536-p1;
        uint32_t cl = bit ? p0 : 0;
        uint32_t ch = bit ? 65536 : p0;
        uint64_t range=(uint64_t)high-low+1;
        high = low + (uint32_t)((range*ch)/65536ULL - 1);
        low  = low + (uint32_t)((range*cl)/65536ULL);
        for (;;) {
            if (high < 0x80000000u) {
                outbit_pending(0);
            } else if (low >= 0x80000000u) {
                outbit_pending(1);
                low-=0x80000000u; high-=0x80000000u;
            } else if (low>=0x40000000u && high<0xc0000000u) {
                pending++; low-=0x40000000u; high-=0x40000000u;
            } else break;
            low <<= 1;
            high = (high<<1)|1u;
        }
    }
    void finish() {
        pending++;
        if (low < 0x40000000u) outbit_pending(0);
        else outbit_pending(1);
        bio.flush();
    }
};

struct ArithDec {
    uint32_t low=0, high=0xffffffffu, value=0;
    BitIn bin;
    ArithDec(const uint8_t*p,size_t n):bin(p,n) {
        for (int i=0;i<32;i++) value=(value<<1)|bin.get();
    }
    inline int decode(uint32_t p1) {
        if (p1<1) p1=1;
        if (p1>65535) p1=65535;
        uint32_t p0=65536-p1;
        uint64_t range=(uint64_t)high-low+1;
        uint32_t scaled=(uint32_t)((((uint64_t)(value-low)+1)*65536ULL-1)/range);
        int bit = (scaled >= p0);
        uint32_t cl = bit ? p0 : 0;
        uint32_t ch = bit ? 65536 : p0;
        high = low + (uint32_t)((range*ch)/65536ULL - 1);
        low  = low + (uint32_t)((range*cl)/65536ULL);
        for (;;) {
            if (high < 0x80000000u) {
            } else if (low >= 0x80000000u) {
                value-=0x80000000u; low-=0x80000000u; high-=0x80000000u;
            } else if (low>=0x40000000u && high<0xc0000000u) {
                value-=0x40000000u; low-=0x40000000u; high-=0x40000000u;
            } else break;
            low <<= 1;
            high = (high<<1)|1u;
            value = (value<<1)|bin.get();
        }
        return bit;
    }
};

// ---------------- context models ----------------
struct HEntry { uint16_t chk; uint8_t n0,n1; };
static_assert(sizeof(HEntry)==4, "entry size");

struct HashModel {
    vector<HEntry> t;
    uint64_t mask=0;
    void init(int bits) {
        size_t n=(size_t)1<<bits;
        t.assign(n, HEntry{0,0,0});
        mask=n-1;
    }
    inline HEntry* access(uint64_t base, int c0, int &n0, int &n1) {
        uint64_t h = base ^ c0rand[c0];
        uint32_t idx=(uint32_t)(h & mask);
        uint16_t chk=(uint16_t)(h>>48);
        HEntry *e=&t[idx];
        if (e->chk != chk) { e->chk=chk; e->n0=0; e->n1=0; }
        n0=e->n0; n1=e->n1;
        return e;
    }
    static inline void update(HEntry*e,int bit) {
        int n0=e->n0, n1=e->n1;
        if (bit) {
            if (n1<255) n1++;
            else { n0=(n0+1)>>1; n1=(n1+1)>>1; }
        } else {
            if (n0<255) n0++;
            else { n0=(n0+1)>>1; n1=(n1+1)>>1; }
        }
        e->n0=(uint8_t)n0; e->n1=(uint8_t)n1;
    }
};

struct MatchEntry { uint32_t pos; uint32_t chk; };
struct Ind3Entry { uint32_t key; uint32_t val; };

struct APM {
    int nctx=0;
    int NB=33;
    int shift=7;
    int half=64;
    vector<uint16_t> n0, n1;
    void init(int ctxs,int nbins=33) {
        nctx=ctxs;
        NB=nbins;
        int t=0;
        while ((1<<t) < (NB-1)) t++;
        if ((1<<t)!=(NB-1)) t=5;
        shift=12-t; // 4096/(NB-1) = 2^shift
        half=1<<(shift-1);
        n0.assign((size_t)nctx*NB,0);
        n1.assign((size_t)nctx*NB,0);
        int step=4096/(NB-1);
        for (int c=0;c<nctx;c++) {
            for (int b=0;b<NB;b++) {
                int s=-MAXS + b*step;
                uint16_t p=sigmoid16(s);
                int ones=(int)std::lround(64.0 * (double)p / 65535.0);
                if (ones<0) ones=0;
                if (ones>64) ones=64;
                size_t i=(size_t)c*NB+b;
                n1[i]=(uint16_t)ones;
                n0[i]=(uint16_t)(64-ones);
            }
        }
    }
    struct Query { int c, b0, b1, w1; uint16_t p; };
    inline Query query(int ctx,int s) const {
        if (s<-MAXS) s=-MAXS;
        if (s> MAXS) s= MAXS;
        int pos=s+MAXS;
        int b=pos>>shift;
        int fr=pos & ((1<<shift)-1);
        if (b>=NB-1) { b=NB-1; fr=0; }
        int b0=b, b1=(b<NB-1?b+1:NB-1);
        size_t i0=(size_t)ctx*NB+b0;
        size_t i1=(size_t)ctx*NB+b1;
        uint16_t p0=prob16_lut[((size_t)n0[i0]<<10)|n1[i0]];
        uint16_t p1=(b1==b0)?p0:prob16_lut[((size_t)n0[i1]<<10)|n1[i1]];
        int den=1<<shift;
        uint32_t pp=((uint32_t)p0*(den-fr)+(uint32_t)p1*fr+den/2)/den;
        if (pp>65535) pp=65535;
        Query q; q.c=ctx; q.b0=b0; q.b1=b1; q.w1=fr; q.p=(uint16_t)pp;
        return q;
    }
    inline void update(const Query&q,int bit) {
        int b=(q.w1<half?q.b0:q.b1);
        size_t i=(size_t)q.c*NB+b;
        uint16_t a=n0[i], c=n1[i];
        if (bit) {
            if (c<1023) c++;
            else { a=(a+1)>>1; c=(c+1)>>1; }
        } else {
            if (a<1023) a++;
            else { a=(a+1)>>1; c=(c+1)>>1; }
        }
        n0[i]=a; n1[i]=c;
    }
};

static inline int match_bucket(int len) {
    if (len<4) return 0;
    if (len<=5) return 1;
    if (len<=7) return 2;
    if (len<=9) return 3;
    if (len<=11) return 4;
    if (len<=15) return 5;
    if (len<=23) return 6;
    if (len<=31) return 7;
    if (len<=47) return 8;
    if (len<=63) return 9;
    if (len<=95) return 10;
    if (len<=127) return 11;
    if (len<=255) return 12;
    return 13;
}

// ---------------- predictor ----------------
struct Predictor {
    static const int NH=25;      // hashed context models
    static const int NM=3+NH;    // exact orders 0,1,2 + hashed models
    static const int KFEAT=NM+2; // bias + NM model logits + match logit
    static const int MAXCTX=2048; // maximum mixer-context count

    size_t N;
    vector<uint8_t>* buf;

    vector<uint16_t> t0, t1, t2;

    // hashed models:
    // 0:ord3 1:ord4 2:ord5 3:ord6 4:ord7 5:ord8
    // 6:sp13 7:sp24 8:sp124 9:sp135
    // 10:word1 11:word2 12:word3
    // 13:line 14:tag 15:run
    // 16:indirect1 17:indirect2
    // 18:wordtail 19:classhist 20:sp14 21:colb1
    // 22:lower4 23:lower8 24:indirect3
    HashModel hm[NH];
    vector<Ind3Entry> ind3tab;
    uint64_t ind3mask=0;
    vector<uint32_t> ind1, ind2;
    uint64_t word_tail=0;
    uint32_t class_hist=0;

    vector<MatchEntry> mt4, mt8, mt12;
    uint64_t mt4mask=0, mt8mask=0, mt12mask=0;
    int match_len=0;
    int match_pos=-1;
    int match_pred_byte=-1;
    bool match_active=false;
    vector<uint16_t> mn0, mn1; // 14 buckets * 8 bit positions

    uint64_t word_hash=0, prev_word_hash=0, prev2_word_hash=0;
    int word_len=0;
    uint64_t line_hash=0;
    int col=0;
    bool in_tag=false;
    uint64_t tag_hash=0, last_tag_hash=0;
    int since_tag=0;
    uint8_t last_byte=0;
    int run_len=0;
    bool have_prev=false;
    uint64_t hist=0;
    uint64_t hist_lower=0;
    bool hactive[NH];
    uint32_t disabled_mask=0;

    APM apm1, apm2, apm3, apm4;
    int w[NM];
    int wmatch;
    bool fit_mode=false;
    bool useLS=false;
    int ls_mode=0;
    int apm_enable=1;
    int apm_nbins=33;
    int semclass_enable=1;
    int apm3_enable=1;
    int apm3_mode=1;
    int apm4_enable=0;
    vector<float> lsW;

    uint64_t bases[NH];
    HEntry* curH[NH];
    int curL[NH];
    int curExIdx[3];
    int curExL[3];
    int curAllL[NM];

    int curMatchCtx=-1;
    bool curMatchUsed=false;
    int curMatchBit=0;
    int curMatchLogit=0;

    APM::Query curQ1, curQ2, curQ3, curQ4;

    Predictor(size_t n, vector<uint8_t>* b):N(n),buf(b) {
        int hbits=20;
        while (((size_t)1<<hbits) < std::max<size_t>((size_t)1<<20, n/3)) hbits++;
        if (hbits>25) hbits=25;
        const char* edm=getenv("CM_DISABLE");
        if (edm) disabled_mask=(uint32_t)strtoul(edm,nullptr,0);
        const char* ehb=getenv("CM_HBITS");
        if (ehb) { int v=atoi(ehb); if (v>=16 && v<=27) hbits=v; }
        for (int i=0;i<NH;i++) hm[i].init(hbits);

        int mbits=20;
        while (((size_t)1<<mbits) < std::max<size_t>((size_t)1<<20, n/2)) mbits++;
        if (mbits>25) mbits=25;
        const char* emb=getenv("CM_MBITS");
        if (emb) { int v=atoi(emb); if (v>=16 && v<=26) mbits=v; }
        size_t mn=(size_t)1<<mbits;
        MatchEntry empty_m{0xffffffffu,0};
        mt4.assign(mn, empty_m);
        mt8.assign(mn, empty_m);
        mt12.assign(mn, empty_m);
        mt4mask=mt8mask=mt12mask=mn-1;

        t0.assign(256,0);
        t1.assign(256*256,0);
        t2.assign(65536*256,0);
        ind1.assign(256,0);
        ind2.assign(65536,0);
        int ibits=18;
        while (((size_t)1<<ibits) < std::max<size_t>((size_t)1<<18, n/16)) ibits++;
        if (ibits>22) ibits=22;
        size_t insz=(size_t)1<<ibits;
        ind3tab.assign(insz, Ind3Entry{0,0});
        ind3mask=insz-1;
        mn0.assign(14*8,0);
        mn1.assign(14*8,0);

        const char* eab=getenv("CM_APMBINS");
        if (eab) { int v=atoi(eab); if (v==33||v==65||v==129) apm_nbins=v; }
        const char* esc=getenv("CM_SEMCLASS"); if(esc) semclass_enable=atoi(esc);
        const char* ea3=getenv("CM_APM3"); if(ea3) apm3_enable=atoi(ea3);
        const char* ea3m=getenv("CM_APM3MODE"); if(ea3m) apm3_mode=atoi(ea3m);
        apm1.init(256*16,apm_nbins);
        apm2.init(256*16,apm_nbins);
        apm3.init(256*8,apm_nbins);
        apm4.init(256,apm_nbins);
        const char* ea4=getenv("CM_APM4"); if(ea4) apm4_enable=atoi(ea4);

        const char* eap=getenv("CM_APM");
        if (eap) apm_enable=atoi(eap);
        int defw[NM]={2,3,4, 5,5,5,2,0,1, 0,0,0,0, 1,1,0, 0,0,0, 0,0, 0,0,0,0, 0,0, 0};
        for (int i=0;i<NM;i++) w[i]=defw[i];
        wmatch=8;

        const char* ew=getenv("CM_WEIGHTS");
        if (ew) {
            int a[64]={0}, cnt=0;
            const char* p=ew;
            while (cnt<64 && *p) {
                char* e=nullptr;
                long v=strtol(p,&e,10);
                if (e==p) break;
                a[cnt++]=(int)v;
                p=e;
                if (*p==',') p++;
            }
            if (cnt>=NM) {
                for (int i=0;i<NM;i++) w[i]=a[i];
                if (cnt>=NM+1) wmatch=a[NM];
            }
        }
    }

    inline void set_fit(bool f) { fit_mode=f; }
    inline void set_mix_mode(int m) { ls_mode=m; }
    void set_ls_weights(const vector<float>& ww, int mode) {
        useLS=true;
        lsW=ww;
        ls_mode=mode;
    }
    inline int mix_context(int c0) const {
        if (ls_mode==1) return (c0<<1) | (match_active?1:0);
        if (ls_mode==2) return (c0<<3) | (int)((hist&0xff)>>5);
        if (ls_mode==3) {
            int q=0;
            if (match_active) {
                int mb=match_bucket(match_len);
                q = (mb<=2?1:(mb<=5?2:(mb<=8?3:4)));
            }
            return (c0<<3)|q;
        }
        if (ls_mode==4) return (c0<<3) | byte_class((uint8_t)(hist&0xff));
        if (ls_mode==5) {
            int cg=3;
            uint8_t pc=(uint8_t)(hist&0xff);
            if ((pc>='a'&&pc<='z')||(pc>='A'&&pc<='Z')||pc>=128) cg=0;
            else if (pc>='0'&&pc<='9') cg=1;
            else if (pc==' '||pc=='\n'||pc=='\t') cg=2;
            return (c0<<3) | (match_active?4:0) | cg;
        }
        return c0;
    }

    inline void compute_bases() {
        uint64_t h=hist;
        bases[0]=mix64((h & 0xffffffULL) ^ 0x1111111111111111ULL);
        bases[1]=mix64((h & 0xffffffffULL) ^ 0x2222222222222222ULL);
        bases[2]=mix64((h & 0xffffffffffULL) ^ 0x2222222222222223ULL);
        bases[3]=mix64((h & 0xffffffffffffULL) ^ 0x3333333333333333ULL);
        bases[4]=mix64((h & 0xffffffffffffffULL) ^ 0x3434343434343434ULL);
        bases[5]=mix64(h ^ 0x4444444444444444ULL);
        uint64_t b1=h&0xff, b2=(h>>8)&0xff, b3=(h>>16)&0xff;
        uint64_t b4=(h>>24)&0xff, b5=(h>>32)&0xff;
        bases[6]=mix64((b1 | (b3<<8)) ^ 0x5555555555555555ULL);
        bases[7]=mix64((b2 | (b4<<8)) ^ 0x5656565656565656ULL);
        bases[8]=mix64((b1 | (b2<<8) | (b4<<16)) ^ 0x5757575757575757ULL);
        bases[9]=mix64((b1 | (b3<<8) | (b5<<16)) ^ 0x5858585858585858ULL);
        uint64_t wl=(uint64_t)(word_len<15?word_len:15);
        bases[10]=mix64(word_hash ^ (wl*0x9e3779b97f4a7c15ULL) ^ 0x6666666666666666ULL);
        bases[11]=mix64(word_hash ^ (prev_word_hash*0xd6e8feb86659fd93ULL)
                        ^ (wl*0x94d049bb133111ebULL) ^ 0x7777777777777777ULL);
        bases[12]=mix64(word_hash ^ (prev2_word_hash*0xa0761d6478bd642fULL)
                        ^ (wl*0xe7037ed1a0b428dbULL) ^ 0x7878787878787878ULL);
        uint64_t colb=(uint64_t)(col<32?col:31);
        bases[13]=mix64(line_hash ^ (colb*0x9e3779b97f4a7c15ULL) ^ 0x8888888888888888ULL);
        uint64_t st=(uint64_t)(since_tag<16?since_tag:15);
        if (in_tag) bases[14]=mix64(tag_hash ^ (last_tag_hash*0x9e3779b97f4a7c15ULL) ^ 0x9999999999999999ULL);
        else bases[14]=mix64(last_tag_hash ^ (st*0xbf58476d1ce4e5b9ULL) ^ 0x9a9a9a9a9a9a9a9aULL);
        uint64_t rl=(uint64_t)(run_len<32?run_len:31);
        bases[15]=mix64((((uint64_t)last_byte) | (rl<<8)) ^ 0xaaaaaaaaaaaaaaaaULL);
        bases[16]=mix64((b1 | ((uint64_t)ind1[(size_t)b1]<<8)) ^ 0xb1b1b1b1b1b1b1b1ULL);
        bases[17]=mix64(((h & 0xffffULL) | ((uint64_t)ind2[(size_t)(h&0xffff)]<<16)) ^ 0xb2b2b2b2b2b2b2b2ULL);
        uint64_t wl2=(uint64_t)(word_len<15?word_len:15);
        bases[18]=mix64((word_tail & 0xffffULL) ^ (wl2<<16) ^ 0xc1c1c1c1c1c1c1c1ULL);
        bases[19]=mix64((uint64_t)class_hist ^ 0xc2c2c2c2c2c2c2c2ULL);
        bases[20]=mix64((b1 | (b4<<8)) ^ 0xc3c3c3c3c3c3c3c3ULL);
        bases[21]=mix64((b1 | (colb<<8)) ^ 0xc4c4c4c4c4c4c4c4ULL);
        bases[22]=mix64((hist_lower & 0xffffffffULL) ^ 0xd1d1d1d1d1d1d1d1ULL);
        bases[23]=mix64(hist_lower ^ 0xd2d2d2d2d2d2d2d2ULL);
        uint32_t old3=(uint32_t)(h & 0xffffffULL);
        uint64_t ih=mix64((uint64_t)old3 ^ 0xe3e3e3e3e3e3e3e3ULL);
        size_t iidx=(size_t)(ih & ind3mask);
        uint32_t iv=(ind3tab[iidx].key==old3)?ind3tab[iidx].val:0;
        bases[24]=mix64(((uint64_t)old3 | ((uint64_t)iv<<24)) ^ 0xe4e4e4e4e4e4e4e4ULL);

        hactive[0]=hactive[1]=hactive[2]=hactive[3]=hactive[4]=hactive[5]=true;
        hactive[6]=hactive[7]=hactive[8]=hactive[9]=true;
        hactive[10]=(word_len>0);
        hactive[11]=(word_len>0 || prev_word_hash!=0);
        hactive[12]=(word_len>0 || prev2_word_hash!=0);
        hactive[13]=(col>0);
        hactive[14]=(in_tag || last_tag_hash!=0);
        hactive[15]=have_prev;
        hactive[16]=hactive[17]=true;
        hactive[18]=(word_len>0);
        hactive[19]=hactive[20]=true;
        hactive[21]=(col>0);
        hactive[22]=hactive[23]=true;
        hactive[24]=true;
        if (disabled_mask) {
            for (int m=0;m<NH;m++) if (disabled_mask & (1u<<m)) hactive[m]=false;
        }
    }

    inline void before_byte(size_t pos) {
        // Parallel hash tables with context lengths 4, 8, and 12 bytes.
        uint64_t h4=0,h8=0,h12=0;
        uint32_t idx4=0,idx8=0,idx12=0,chk4=0,chk8=0,chk12=0;
        if (pos>=4) {
            h4=mix64((hist & 0xffffffffULL) ^ 0x13579bdf2468ace0ULL);
            idx4=(uint32_t)(h4 & mt4mask); chk4=(uint32_t)(h4>>32);
        }
        if (pos>=8) {
            h8=mix64(hist ^ 0xabcdef0123456789ULL);
            idx8=(uint32_t)(h8 & mt8mask); chk8=(uint32_t)(h8>>32);
        }
        if (pos>=12) {
            uint32_t older = (uint32_t)(*buf)[pos-12]
                           | ((uint32_t)(*buf)[pos-11]<<8)
                           | ((uint32_t)(*buf)[pos-10]<<16)
                           | ((uint32_t)(*buf)[pos-9]<<24);
            h12=mix64(hist ^ ((uint64_t)older * 0x9e3779b97f4a7c15ULL) ^ 0x0fedcba987654321ULL);
            idx12=(uint32_t)(h12 & mt12mask); chk12=(uint32_t)(h12>>32);
        }
        if (!match_active) {
            int best_len=0, best_pos=-1;
            auto try_candidate=[&](const MatchEntry &e,uint32_t chk,int minlen){
                if (e.chk!=chk || e.pos==(uint32_t)-1 || (size_t)e.pos>=pos) return;
                int cand=(int)e.pos;
                int l=0;
                const int lim=64;
                while (l<lim) {
                    int a=(int)pos-1-l;
                    int b=cand-1-l;
                    if (a<0 || b<0) break;
                    if ((*buf)[(size_t)a] != (*buf)[(size_t)b]) break;
                    l++;
                }
                if (l>=minlen && l>best_len) { best_len=l; best_pos=cand; }
            };
            if (pos>=4) try_candidate(mt4[idx4],chk4,4);
            if (pos>=8) try_candidate(mt8[idx8],chk8,8);
            if (pos>=12) try_candidate(mt12[idx12],chk12,12);
            if (best_len>=4) {
                match_pos=best_pos;
                match_len=best_len;
                match_active=true;
            }
        }
        if (pos>=4) { mt4[idx4].pos=(uint32_t)pos; mt4[idx4].chk=chk4; }
        if (pos>=8) { mt8[idx8].pos=(uint32_t)pos; mt8[idx8].chk=chk8; }
        if (pos>=12) { mt12[idx12].pos=(uint32_t)pos; mt12[idx12].chk=chk12; }

        if (match_active) {
            if (match_pos<0 || (size_t)match_pos>=pos) {
                match_active=false;
                match_pred_byte=-1;
            } else {
                match_pred_byte=(*buf)[(size_t)match_pos];
            }
        } else {
            match_pred_byte=-1;
        }
        compute_bases();
    }

    inline void gather(int bitpos, int c0) {
        // exact order 0
        {
            uint16_t v=t0[c0];
            int n0=(v>>8)&255, n1=v&255;
            curExIdx[0]=c0;
            curExL[0]=logit8[(n0<<8)|n1];
            curAllL[0]=curExL[0];
        }
        // exact order 1
        {
            int idx=((int)(hist&0xff)<<8)|c0;
            uint16_t v=t1[idx];
            int n0=(v>>8)&255, n1=v&255;
            curExIdx[1]=idx;
            curExL[1]=logit8[(n0<<8)|n1];
            curAllL[1]=curExL[1];
        }
        // exact order 2
        {
            int idx=((int)(hist&0xffff)<<8)|c0;
            uint16_t v=t2[idx];
            int n0=(v>>8)&255, n1=v&255;
            curExIdx[2]=idx;
            curExL[2]=logit8[(n0<<8)|n1];
            curAllL[2]=curExL[2];
        }
        for (int m=0;m<NH;m++) {
            int mi=3+m;
            bool act=hactive[m];
            if (!act) {
                curH[m]=nullptr;
                curL[m]=0;
                curAllL[mi]=0;
                continue;
            }
            int n0,n1;
            HEntry *e=hm[m].access(bases[m],c0,n0,n1);
            curH[m]=e;
            curL[m]=logit8[(n0<<8)|n1];
            curAllL[mi]=curL[m];
        }
        curMatchCtx=-1;
        curMatchUsed=false;
        curMatchBit=0;
        curMatchLogit=0;
        if (match_active) {
            curMatchUsed=true;
            curMatchBit=(match_pred_byte>>(7-bitpos))&1;
            int mb=match_bucket(match_len);
            int mc=mb*8+bitpos;
            curMatchCtx=mc;
            uint16_t a=mn0[mc], b=mn1[mc]; // a=incorrect, b=correct
            uint16_t pp=prob16_lut[((size_t)a<<10)|b]; // P(correct)
            int ml=logit16[pp];
            if (ml<-MAXS) ml=-MAXS;
            if (ml> MAXS) ml= MAXS;
            curMatchLogit = curMatchBit ? ml : -ml;
        }
    }

    static inline int byte_class(uint8_t c) {
        if (c>='a'&&c<='z') return 0;
        if (c>='A'&&c<='Z') return 1;
        if (c>='0'&&c<='9') return 2;
        if (c==' ') return 3;
        if (c=='\n') return 4;
        if (c=='<'||c=='>'||c=='/'||c=='=') return 5;
        if (c>=128) return 6;
        return 7;
    }
    inline int mix_and_apm(int c0) {
        int S;
        if (useLS) {
            int mctx=mix_context(c0);
            if ((size_t)mctx*KFEAT >= lsW.size()) mctx=c0;
            const float* ww=&lsW[(size_t)mctx*KFEAT];
            double val=(double)ww[0];
            const double inv=1.0/256.0;
            for (int m=0;m<NM;m++) {
                val += (double)ww[1+m] * ((double)curAllL[m]*inv);
            }
            val += (double)ww[1+NM] * ((double)curMatchLogit*inv);
            S=(int)std::lround(val*256.0);
        } else {
            int sum=0;
            for (int i=0;i<3;i++) sum += w[i]*curExL[i];
            for (int m=0;m<NH;m++) sum += w[3+m]*curL[m];
            if (curMatchUsed) sum += wmatch*curMatchLogit;
            S=(sum + (sum>=0?8:-8))/16;
        }
        if (S<-MAXS) S=-MAXS;
        if (S> MAXS) S= MAXS;
        if (!apm_enable) return (int)sigmoid16(S);
        int prevclass;
        if (semclass_enable) prevclass=(int)((hist&0xff)>>4);
        else prevclass=(int)((hist&0xff)>>5);
        APM::Query q1=apm1.query((c0<<4)|prevclass, S);
        int s2=logit16[q1.p];
        if (s2<-MAXS) s2=-MAXS;
        if (s2> MAXS) s2= MAXS;
        int mstate=match_active?match_bucket(match_len):0;
        if (mstate>15) mstate=15;
        APM::Query q2=apm2.query((c0<<4)|mstate, s2);
        curQ1=q1; curQ2=q2;
        uint16_t pout=q2.p;
        if (apm3_enable) {
            int hb=0;
            if (apm3_mode==1) {
                if (in_tag) hb=7;
                else if (word_len==0) hb=(col==0?0:1);
                else if (word_len==1) hb=2;
                else if (word_len<=3) hb=3;
                else if (word_len<=7) hb=4;
                else if (word_len<=15) hb=5;
                else hb=6;
            } else {
                int act=0;
                for (int m=3;m<NM;m++) if (curAllL[m]!=0) act++;
                hb=(act>=21?7:act>>2);
            }
            int s3=logit16[pout];
            if (s3<-MAXS) s3=-MAXS;
            if (s3> MAXS) s3= MAXS;
            APM::Query q3=apm3.query((c0<<3)|hb, s3);
            curQ3=q3;
            pout=q3.p;
        }
        if (apm4_enable) {
            int s4=logit16[pout];
            if (s4<-MAXS) s4=-MAXS;
            if (s4> MAXS) s4= MAXS;
            APM::Query q4=apm4.query(c0,s4);
            curQ4=q4;
            pout=q4.p;
        }
        return (int)pout;
    }

    inline int predict_bit(int bitpos, int c0) {
        gather(bitpos,c0);
        return mix_and_apm(c0);
    }

    static inline void upd_pack8(uint16_t &v,int bit) {
        int n0=v>>8, n1=v&255;
        if (bit) {
            if (n1<255) n1++;
            else { n0=(n0+1)>>1; n1=(n1+1)>>1; }
        } else {
            if (n0<255) n0++;
            else { n0=(n0+1)>>1; n1=(n1+1)>>1; }
        }
        v=(uint16_t)((n0<<8)|n1);
    }

    inline void update_after_bit(int bit,int bitpos,int c0,bool do_apm) {
        upd_pack8(t0[c0],bit);
        upd_pack8(t1[curExIdx[1]],bit);
        upd_pack8(t2[curExIdx[2]],bit);
        for (int m=0;m<NH;m++) {
            if (curH[m]) HashModel::update(curH[m],bit);
        }
        if (curMatchUsed) {
            int mc=curMatchCtx;
            uint16_t a=mn0[mc], b=mn1[mc]; // a=incorrect, b=correct
            if (bit==curMatchBit) {
                if (b<1023) b++; else { a=(a+1)>>1; b=(b+1)>>1; }
            } else {
                if (a<1023) a++; else { a=(a+1)>>1; b=(b+1)>>1; }
            }
            mn0[mc]=a; mn1[mc]=b;
            if (bit!=curMatchBit) match_active=false;
        }
        if (do_apm && apm_enable) {
            apm1.update(curQ1,bit);
            apm2.update(curQ2,bit);
            if (apm3_enable) apm3.update(curQ3,bit);
            if (apm4_enable) apm4.update(curQ4,bit);
        }
    }

    static inline bool is_letter(uint8_t c) {
        return (c>='A'&&c<='Z') || (c>='a'&&c<='z') || c>=128;
    }

    inline void update_byte_state(uint8_t c,size_t pos) {
        if (is_letter(c)) {
            uint8_t wc=(c>='A'&&c<='Z')?(uint8_t)(c+32):c;
            word_hash = word_hash*0x100000001b3ULL + (uint64_t)wc + 1;
            word_tail = (word_tail<<8) | (uint64_t)wc;
            word_len++;
        } else {
            if (word_len>0) {
                prev2_word_hash=prev_word_hash;
                prev_word_hash=word_hash;
            }
            word_hash=0;
            word_tail=0;
            word_len=0;
        }
        class_hist = (class_hist<<4) | (uint32_t)byte_class(c);
        // line state
        if (c=='\n') {
            line_hash=0; col=0;
        } else {
            if (col<8) line_hash = line_hash*0x100000001b3ULL + (uint64_t)c + 1;
            if (col<255) col++;
        }
        // markup tag state
        if (c=='<') {
            in_tag=true; tag_hash=0;
        } else if (in_tag) {
            if (c=='>') {
                in_tag=false;
                if (tag_hash!=0) last_tag_hash=tag_hash;
                tag_hash=0; since_tag=0;
            } else {
                tag_hash = tag_hash*0x100000001b3ULL + (uint64_t)c + 1;
            }
        } else {
            if (since_tag<15) since_tag++;
        }
        // run state
        if (have_prev && c==last_byte) {
            if (run_len<1000000) run_len++;
        } else {
            last_byte=c; run_len=1; have_prev=true;
        }
        uint32_t old3=(uint32_t)(hist & 0xffffff);
        uint64_t ih=mix64((uint64_t)old3 ^ 0xe3e3e3e3e3e3e3e3ULL);
        size_t iidx=(size_t)(ih & ind3mask);
        if (ind3tab[iidx].key != old3) { ind3tab[iidx].key=old3; ind3tab[iidx].val=0; }
        ind3tab[iidx].val=(ind3tab[iidx].val<<8)|(uint32_t)c;
        uint32_t old1=(uint32_t)(hist & 0xff);
        uint32_t old2=(uint32_t)(hist & 0xffff);
        ind1[old1]=(ind1[old1]<<8)|(uint32_t)c;
        ind2[old2]=(ind2[old2]<<8)|(uint32_t)c;
        if (match_active) {
            match_pos++;
            if (match_len<1000000) match_len++;
        }
        uint8_t lc=(c>='A'&&c<='Z')?(uint8_t)(c+32):c;
        hist_lower=(hist_lower<<8)|lc;
        hist=(hist<<8)|c;
    }
};

// ---------------- main ----------------
static bool read_file(const char* path, vector<uint8_t>& out) {
    FILE* f=fopen(path,"rb");
    if (!f) return false;
    if (fseek(f,0,SEEK_END)!=0) { fclose(f); return false; }
    long long sz=ftell(f);
    if (sz<0) { fclose(f); return false; }
    fseek(f,0,SEEK_SET);
    out.resize((size_t)sz);
    size_t rd=0;
    while (rd<out.size()) {
        size_t n=fread(out.data()+rd,1,out.size()-rd,f);
        if (n==0) break;
        rd+=n;
    }
    fclose(f);
    return rd==out.size();
}

static bool write_file(const char* path,const uint8_t* p,size_t n) {
    FILE* f=fopen(path,"wb");
    if (!f) return false;
    size_t wr=fwrite(p,1,n,f);
    fclose(f);
    return wr==n;
}

static bool solve_linear(const double* A_in,const double* b_in,double* x,int K) {
    double A[32][33];
    for (int i=0;i<K;i++) {
        for (int j=0;j<K;j++) A[i][j]=A_in[i*K+j];
        A[i][K]=b_in[i];
    }
    for (int col=0;col<K;col++) {
        int piv=col;
        double best=std::fabs(A[piv][col]);
        for (int r=col+1;r<K;r++) {
            double v=std::fabs(A[r][col]);
            if (v>best) { best=v; piv=r; }
        }
        if (best<1e-12) return false;
        if (piv!=col) {
            for (int j=col;j<=K;j++) std::swap(A[col][j],A[piv][j]);
        }
        double d=A[col][col];
        for (int r=col+1;r<K;r++) {
            double f=A[r][col]/d;
            if (f==0.0) continue;
            A[r][col]=0.0;
            for (int j=col+1;j<=K;j++) A[r][j]-=f*A[col][j];
        }
    }
    for (int i=K-1;i>=0;i--) {
        double v=A[i][K];
        for (int j=i+1;j<K;j++) v-=A[i][j]*x[j];
        x[i]=v/A[i][i];
    }
    return true;
}

struct FittedMixer {
    vector<int16_t> qw;
    vector<float> fw;
};

// Logistic regression fitted by direct Newton/IRLS linear solves (no gradient steps).
struct FitSample {
    int16_t L[Predictor::NM+1]; // model logits + match logit (scaled by 256)
    uint16_t ctx;
    uint8_t y;
};

static FittedMixer fit_mixer(size_t n, size_t fit_len, vector<uint8_t>& in, int mode) {
    const int K=Predictor::KFEAT;
    const int NC = (mode==0 ? 256 : (mode==1 ? 512 : 2048));

    uint64_t stride=1;
    while (stride*3000000ULL < (uint64_t)fit_len) stride<<=1;
    uint64_t smask=stride-1;

    vector<FitSample> samples;
    samples.reserve((size_t)((double)fit_len/(double)stride*8.0)+1024);

    // First pass gathers model probability features without coding.
    {
        Predictor pred(n,&in);
        pred.set_fit(true);
        pred.set_mix_mode(mode);
        for (size_t pos=0;pos<fit_len;pos++) {
            bool sample = ((((uint64_t)pos * 0x9E3779B97F4A7C15ULL)>>48) & smask)==0;
            pred.before_byte(pos);
            int c0=1;
            uint8_t byte=in[pos];
            for (int bp=0;bp<8;bp++) {
                int bit=(byte>>(7-bp))&1;
                pred.gather(bp,c0);
                if (sample) {
                    FitSample sm;
                    for (int m=0;m<Predictor::NM;m++) sm.L[m]=(int16_t)pred.curAllL[m];
                    sm.L[Predictor::NM]=(int16_t)pred.curMatchLogit;
                    sm.ctx=(uint16_t)pred.mix_context(c0);
                    sm.y=(uint8_t)bit;
                    samples.push_back(sm);
                }
                pred.update_after_bit(bit,bp,c0,false);
                c0=(c0<<1)|bit;
            }
            pred.update_byte_state(byte,pos);
        }
    }

    double ridge=1.0;
    const char* er=getenv("CM_RIDGE");
    if (er) ridge=atof(er);
    int niter=8;
    const char* ei=getenv("CM_ITERS");
    if (ei) niter=atoi(ei);
    if (niter<1) niter=1;
    if (niter>8) niter=8;
    int do_clip=0;
    const char* ec=getenv("CM_LSCLIP");
    if (ec) do_clip=atoi(ec);

    vector<double> theta((size_t)NC*K,0.0);
    vector<double> G((size_t)NC*K);
    vector<double> H((size_t)NC*K*K);

    for (int it=0;it<niter;it++) {
        std::fill(G.begin(),G.end(),0.0);
        std::fill(H.begin(),H.end(),0.0);
        for (const FitSample &sm : samples) {
            int ctx=sm.ctx;
            const double* th=&theta[(size_t)ctx*K];
            double x[32];
            x[0]=1.0;
            const double inv=1.0/256.0;
            for (int m=0;m<Predictor::NM+1;m++) x[1+m]=(double)sm.L[m]*inv;
            double z=0.0;
            for (int i=0;i<K;i++) z+=th[i]*x[i];
            if (z>20.0) z=20.0;
            if (z<-20.0) z=-20.0;
            double pr=1.0/(1.0+std::exp(-z));
            double diff=pr-(double)sm.y;
            double ww=pr*(1.0-pr);
            double* Gc=&G[(size_t)ctx*K];
            double* Hc=&H[(size_t)ctx*K*K];
            for (int i=0;i<K;i++) {
                Gc[i]+=diff*x[i];
                double wx=ww*x[i];
                for (int j=0;j<=i;j++) Hc[i*K+j]+=wx*x[j];
            }
        }
        for (int ctx=0;ctx<NC;ctx++) {
            double* th=&theta[(size_t)ctx*K];
            double* Gc=&G[(size_t)ctx*K];
            double* Hc=&H[(size_t)ctx*K*K];
            for (int i=0;i<K;i++) {
                for (int j=0;j<i;j++) Hc[j*K+i]=Hc[i*K+j];
                Hc[i*K+i] += (i==0 ? 1e-7 : ridge);
                Gc[i] += (i==0 ? 0.0 : ridge*th[i]);
            }
            double step[32];
            for (int i=0;i<K;i++) step[i]=0.0;
            if (solve_linear(Hc,Gc,step,K)) {
                for (int i=0;i<K;i++) {
                    th[i]-=step[i];
                    if (do_clip && i>=1 && th[i]<0.0) th[i]=0.0;
                    if (th[i]>30.0) th[i]=30.0;
                    if (th[i]<-30.0) th[i]=-30.0;
                }
            }
        }
    }

    FittedMixer fm;
    fm.qw.assign((size_t)NC*K,0);
    fm.fw.assign((size_t)NC*K,0.0f);
    const double qscale=1024.0;
    for (size_t i=0;i<theta.size();i++) {
        double v=theta[i]*qscale;
        if (v>32760.0) v=32760.0;
        if (v<-32760.0) v=-32760.0;
        int qi=(int)std::lround(v);
        fm.qw[i]=(int16_t)qi;
        fm.fw[i]=(float)qi/qscale;
    }
    return fm;
}

static inline void write_varint(vector<uint8_t>& out,uint32_t v) {
    while (v>=128) { out.push_back((uint8_t)((v&127)|128)); v>>=7; }
    out.push_back((uint8_t)v);
}
static inline bool read_varint(const vector<uint8_t>& in,size_t &p,uint32_t &v) {
    v=0; int sh=0;
    while (p<in.size() && sh<35) {
        uint8_t b=in[p++];
        v |= (uint32_t)(b&127)<<sh;
        if (!(b&128)) return true;
        sh+=7;
    }
    return false;
}
static inline uint32_t zigzag(int32_t x) { return ((uint32_t)x<<1) ^ (uint32_t)(x>>31); }
static inline int32_t unzigzag(uint32_t u) { return (int32_t)((u>>1) ^ (~(u&1)+1)); }

static int do_encode(const char* inpath,const char* outpath) {
    vector<uint8_t> in;
    if (!read_file(inpath,in)) { fprintf(stderr,"read fail\n"); return 1; }
    uint64_t n=in.size();
    int use_ls=1;
    int mix_mode=5;
    const char* els=getenv("CM_LS");
    if (els) use_ls=atoi(els);
    const char* emc=getenv("CM_MIXCTX");
    if (emc) mix_mode=atoi(emc);
    if (mix_mode<0) mix_mode=0;
    if (mix_mode>5) mix_mode=5;

    if (n==0) use_ls=0;
    size_t fit_len=(size_t)std::min<uint64_t>(n,40000000ULL);
    const char* efl=getenv("CM_FITLEN");
    if (efl) {
        unsigned long long v=strtoull(efl,nullptr,10);
        if (v>0 && v<(unsigned long long)fit_len) fit_len=(size_t)v;
    }
    FittedMixer fm;
    if (use_ls && n>0) fm=fit_mixer((size_t)n,fit_len,in,mix_mode);
    int nctx = (int)(fm.fw.size()/Predictor::KFEAT);

    vector<uint8_t> out;
    out.reserve(n/3+65536);
    for (int i=0;i<8;i++) out.push_back((uint8_t)((n>>(8*i))&255));
    uint8_t flags=(uint8_t)((use_ls?1:0) | (mix_mode<<1));
    out.push_back(flags);
    if (use_ls) {
        out.push_back((uint8_t)(nctx&255));
        out.push_back((uint8_t)(nctx>>8));
        const int K=Predictor::KFEAT;
        for (int c=0;c<nctx;c++) {
            const int16_t *wrow=&fm.qw[(size_t)c*K];
            write_varint(out,zigzag((int32_t)wrow[0]));
            uint32_t mask=0;
            for (int j=1;j<K;j++) if (wrow[j]!=0) mask |= (1u<<(j-1));
            out.push_back((uint8_t)(mask&255));
            out.push_back((uint8_t)((mask>>8)&255));
            out.push_back((uint8_t)((mask>>16)&255));
            out.push_back((uint8_t)((mask>>24)&255));
            for (int j=1;j<K;j++) if (wrow[j]!=0) {
                write_varint(out,zigzag((int32_t)wrow[j]));
            }
        }
    }
    Predictor pred((size_t)n,&in);
    if (use_ls) pred.set_ls_weights(fm.fw,mix_mode);

    ArithEnc ac(&out);
    for (size_t pos=0;pos<in.size();pos++) {
        pred.before_byte(pos);
        int c0=1;
        uint8_t byte=in[pos];
        for (int bp=0;bp<8;bp++) {
            int bit=(byte>>(7-bp))&1;
            uint32_t p1=pred.predict_bit(bp,c0);
            ac.encode(bit,p1);
            pred.update_after_bit(bit,bp,c0,true);
            c0=(c0<<1)|bit;
        }
        pred.update_byte_state(byte,pos);
    }
    ac.finish();
    if (!write_file(outpath,out.data(),out.size())) { fprintf(stderr,"write fail\n"); return 1; }
    return 0;
}

static int do_decode(const char* inpath,const char* outpath) {
    vector<uint8_t> in;
    if (!read_file(inpath,in)) { fprintf(stderr,"read fail\n"); return 1; }
    if (in.size()<9) { fprintf(stderr,"short archive\n"); return 1; }
    uint64_t n=0;
    for (int i=0;i<8;i++) n |= ((uint64_t)in[i])<<(8*i);
    uint8_t flags=in[8];
    size_t off=9;
    vector<float> ls_fw;
    bool use_ls=(flags&1)!=0;
    int mix_mode=(flags>>1)&127;
    int ls_nctx=0;
    if (use_ls) {
        if (in.size()<off+2) { fprintf(stderr,"short header\n"); return 1; }
        ls_nctx=(int)in[off] | ((int)in[off+1]<<8);
        off+=2;
        const int K=Predictor::KFEAT;
        if (ls_nctx<1 || ls_nctx>Predictor::MAXCTX) { fprintf(stderr,"bad nctx\n"); return 1; }
        ls_fw.assign((size_t)ls_nctx*K,0.0f);
        for (int c=0;c<ls_nctx;c++) {
            uint32_t uv;
            if (!read_varint(in,off,uv)) { fprintf(stderr,"short header\n"); return 1; }
            ls_fw[(size_t)c*K]= (float)unzigzag(uv)/1024.0f;
            if (in.size()<off+4) { fprintf(stderr,"short header\n"); return 1; }
            uint32_t mask=(uint32_t)in[off] | ((uint32_t)in[off+1]<<8)
                         | ((uint32_t)in[off+2]<<16) | ((uint32_t)in[off+3]<<24);
            off+=4;
            for (int j=1;j<K;j++) if (mask & (1u<<(j-1))) {
                if (!read_varint(in,off,uv)) { fprintf(stderr,"short header\n"); return 1; }
                ls_fw[(size_t)c*K+j]=(float)unzigzag(uv)/1024.0f;
            }
        }
    }
    vector<uint8_t> out((size_t)n);
    if (n==0) {
        if (!write_file(outpath,out.data(),0)) return 1;
        return 0;
    }
    Predictor pred((size_t)n,&out);
    if (use_ls) pred.set_ls_weights(ls_fw,mix_mode);
    ArithDec ac(in.data()+off,in.size()-off);
    for (size_t pos=0;pos<out.size();pos++) {
        pred.before_byte(pos);
        int c0=1;
        uint8_t byte=0;
        for (int bp=0;bp<8;bp++) {
            uint32_t p1=pred.predict_bit(bp,c0);
            int bit=ac.decode(p1);
            pred.update_after_bit(bit,bp,c0,true);
            byte=(uint8_t)((byte<<1)|bit);
            c0=(c0<<1)|bit;
        }
        out[pos]=byte;
        pred.update_byte_state(byte,pos);
    }
    if (!write_file(outpath,out.data(),out.size())) { fprintf(stderr,"write fail\n"); return 1; }
    return 0;
}

int main(int argc,char**argv) {
    if (argc<2) { fprintf(stderr,"usage: %s e|d in out\n",argv[0]); return 1; }
    init_tables();
    if (argv[1][0]=='e') {
        if (argc!=4) return 1;
        return do_encode(argv[2],argv[3]);
    } else {
        if (argc!=4) return 1;
        return do_decode(argv[2],argv[3]);
    }
}
