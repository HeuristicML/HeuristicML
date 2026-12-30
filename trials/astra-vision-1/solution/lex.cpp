#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;

extern "C" void terms(int n,int d,int nf,const int* indptr,const int* words, const int* ai,const int* bi,
                      const float* weight,const float* distinct,const float* rel,const float* pmi,const float* sem,float* out){
    for(int ix=0;ix<n;++ix,out+=nf){
        int a=ai[ix],b=bi[ix];
        const int* s=words+indptr[a]; int ns=indptr[a+1]-indptr[a];
        const int* t=words+indptr[b]; int nt=indptr[b+1]-indptr[b];
        vector<int> shared,xx,yy;
        float idtot[2]={0},dtot[2]={0},rtot[2]={0};
        for(int j=0;j<2;++j){
            auto& rem=j==0?xx:yy;
            for(int k=0;k<ns;k++){
                int w=s[k];
                idtot[j]+=weight[w]; dtot[j]+=distinct[w]; rtot[j]+=rel[w];
                if(find(t,t+nt,w)==t+nt)rem.push_back(w);
                else if(j==0)shared.push_back(w);
            }
            swap(s,t);swap(ns,nt);
        }
        int h=0;
        float maxid=0,maxd=0,sumid=0,sumd=0,sumr=0;
        for(int i:shared){
            sumid+=weight[i]; sumd+=distinct[i]; sumr+=rel[i];
            maxid=max(maxid,weight[i]);maxd=max(maxd,distinct[i]);
        }
        out[h++]=shared.size();
        out[h++]=sumid;out[h++]=maxid;
        out[h++]=sumd;out[h++]=maxd;out[h++]=sumd-maxd;
        out[h++]=sumr;out[h++]=sumid/(.1f+idtot[0]+idtot[1]);
        out[h++]=sumd/(.1f+dtot[0]+dtot[1]);
        out[h++]=sumr/(.1f+rtot[0]+rtot[1]);
        out[h++]=sumid/(.1f+min(idtot[0],idtot[1]));
        out[h++]=sumd/(.1f+min(dtot[0],dtot[1]));
        out[h++]=min(ns,nt);out[h++]=max(ns,nt);
        out[h++]=max(rtot[0],rtot[1])-sumr;
        if(!pmi)continue;
        float maxconflict=0, allminus=0, allplus=0;
        float allnn=0,allmix=0;
        for(int j=0;j<2;++j){
            auto& rem=j==0?xx:yy;
            for(int i:rem){
                float best=0;
                for(int l=0;l<nt;l++){
                    float u=pmi[(long)i*d+t[l]];
                    best=max(best,u);
                    allminus+=min(u,0.f);allplus+=max(u,0.f);
                    maxconflict=min(maxconflict,u);
                }
                allnn+=best;
                allmix+=rel[i]*best;
            }
            swap(s,t);swap(ns,nt);
        }
        out[h++]=maxconflict;out[h++]=allminus;out[h++]=allplus;
        out[h++]=allnn;out[h++]=allmix;
        for(auto mat:{pmi,sem}){
            float best=0,bad=0,total=0,both=0,agree=0,unexpl=0,unexpm=0;
            for(int pass=0;pass<2;pass++){
                for(int i:xx){
                    float sim=0;
                    for(int j:yy){
                        float v=mat[(long)i*d+j];
                        sim=max(sim,v); bad=min(bad,v); total+=v;
                    }
                    float u=rel[i]*expf(-sim*(mat==pmi?1:4));
                    unexpl+=u;unexpm=max(unexpm,u);
                    best=max(best,sim); both+=sim;
                    agree+=sim*sqrtf(rel[i]);
                }
                swap(xx,yy);
            }
            out[h++]=best;out[h++]=bad;out[h++]=total;out[h++]=both;
            out[h++]=agree;out[h++]=unexpl;out[h++]=unexpm;
        }
    }
}

// For candidate caption pairs compare scores with those of other neighbors in the
// gallery. All measurements are relative to a supplied, fixed similarity matrix.
extern "C" void neighborhood(int n,int m,int nf,int k,const int* ai,const int* bi,
                             const float* sim,const int* neighbors,float* out){
    for(int ix=0;ix<n;++ix,out+=nf){
        int a=ai[ix],b=bi[ix];
        auto s=sim+(long)a*m,t=sim+(long)b*m;
        auto na=neighbors+a*k,nb=neighbors+b*k;
        float x=s[b];
        float e[2][9]={};
        float common=0,combest=0,combmin=0,commonmax=0,mc=0;
        for(int z=0;z<2;z++){
            int rank=k; int ne=0;
            float m1=s[na[0]],m2=s[na[4]],m3=s[na[k-1]],total=0;
            for(int i=0;i<k;i++){
                int j=na[i];
                if(j==b){rank=i;continue;}
                float a1=s[j],a2=t[j];
                total+=a1;
                if(i<6){
                    common+=a2;
                    float mn=min(a1,a2),mx=max(a1,a2);
                    combest=max(combest,a1+a2-0.15f*mx);
                    combmin=max(combmin,mn);
                    commonmax+=mn;
                    mc+=a2>=x;
                }
                ne+=(a2>.8f*a1);
            }
            e[z][0]=rank;e[z][1]=m1-x;e[z][2]=m2-x;e[z][3]=m3-x;
            e[z][4]=total/(k-1)-x;e[z][5]=ne;
            swap(a,b);swap(s,t);swap(na,nb);
        }
        int h=0;
        out[h++]=x;
        for(int z=0;z<6;z++){
            out[h++]=min(e[0][z],e[1][z]);
            out[h++]=max(e[0][z],e[1][z]);
        }
        out[h++]=common;out[h++]=combmin;out[h++]=combest;
        out[h++]=commonmax;out[h++]=mc;
    }
}
