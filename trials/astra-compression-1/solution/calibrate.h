#pragma once
#include "pooling.h"
// Six passes of conditional probability calibration.
struct Cal {
    Hist global[41][6][8]{};
    Hist state[41][6][256]{};
    Hist agreement[33][8][8][8]{};
    Hist context[33][16][16][2]{};
    Hist byte[33][8][256]{};
    Hist relative[33][8][17]{};
    Hist* v[6];
    float bases[6];
    template<int M> inline float estimate(float z,int j,int pre,int group,u64 classes,int last,float pp,const float*x){
        int bz=int(clamp(z,-10.f,10.f)*2+20.5f),b=int(clamp(z,-8.f,8.f)*2+16.5f);
        int n0=0,n1=0;
        for(int i=0;i<M;i++){
            n0+=x[i]<0;
            n1+=x[i]>0;
        }
        v[0]=&global[bz][group][j];
        v[1]=&state[bz][group][pre];
        v[2]=&agreement[b][min(7,n0/2)][min(7,n1/2)][j];
        v[3]=&context[b][classes&15][(classes>>4)&15][j<3];
        v[4]=&byte[b][j][last];
        v[5]=&relative[b][j][int(clamp(pp-z,-8.f,8.f)+8.5f)];
        bases[0]=tbl.prob(z);
        bases[1]=v[0]->estimate(bases[0],8);
        bases[2]=v[1]->estimate(bases[1],32);
        bases[3]=v[2]->estimate(bases[2],32);
        bases[4]=v[3]->estimate(bases[3],64);
        bases[5]=v[4]->estimate(bases[4],64);
        return v[5]->estimate(bases[5],48);
    }
    inline void update(int y){
        for(int i=0;i<6;i++)v[i]->see(bases[i],y);
    }
};
