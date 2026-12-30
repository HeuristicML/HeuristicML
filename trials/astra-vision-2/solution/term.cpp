#include <cmath>
#include <algorithm>
using namespace std;

// Pair features based on aggregating best word-to-sentence associations.
// C are occurrence counts in distinct captions of an image, D within a sentence.
static void evidence(int a,int b,const int* ptr,const int* idx,int V,const float* C,const float* D,const float* idf,const float* df,const float* prior,int n,float* out){
    float den=0.f,denp=0.f,denr=0.f;
    for(int i=ptr[a];i<ptr[a+1];i++){
        int w=idx[i];float z=idf[w];
        // smoothed tendency of recurrence
        float recur=(C[w*V+w]+2.f)/(4*df[w]+12.f);
        float r=max(.01f,recur-prior[w]);
        float best=0.,bestfrac=0.,bestassoc=0.,bestD=0.,best2=0.;
        bool found=false;
        for(int j=ptr[b];j<ptr[b+1];j++){
            int v=idx[j];if(v==w)found=true;
            float c=C[w*V+v],d=D[w*V+v];
            float exp=4*prior[w]*df[v];
            float p=(c+4*prior[w])/(4*df[v]+4.);
            if(v==w)p=max(p,recur);
            float lift=p/prior[w];
            best=max(best,lift);
            if(v!=w)bestfrac=max(bestfrac,lift);
            bestassoc=max(bestassoc,c/sqrtf((df[w]+2)*(df[v]+2)));
            bestD=max(bestD,d/sqrtf((D[w*V+w]+1)*(D[v*V+v]+1)));
            best2=max(best2,(c-exp)/(sqrtf(c+1.f)+1));
        }
        float evidence=logf(best+.01f),evidence2=logf(1.+bestfrac);
        den+=z;denp+=z*z;denr+=r*z;
        if(found){
            out[0]+=1;out[1]+=z;out[2]+=z*z;out[3]+=r*z;out[4]=max(out[4],z);
        }else{
            out[5]+=z*r;out[6]=max(out[6],z*r);out[7]+=r;
        }
        out[8]+=evidence;out[9]+=evidence*r;out[10]+=evidence2;
        out[11]+=z*bestassoc;out[12]+=z*bestD;out[13]+=z*best2;
        out[14]+=z*max(0.f,logf((recur+prior[w])/(prior[w]*(best+.6f))))*r;
        out[15]+=z*best/(best+r/prior[w]+1.);
    }
    out[16]=out[1]/(den+1.e-5f);out[17]=out[2]/(denp+1.e-5f);out[18]=out[3]/(denr+1.e-5f);
    out[19]=out[8]/(den+1.e-5f);out[20]=out[9]/(denr+1.e-5f);out[21]=out[10]/(den+1.e-5f);
    out[22]=out[11]/(den+1.e-5f);out[23]=out[14]/(denr+1.e-5f);out[24]=out[15]/(den+1.e-5f);
}
extern "C" void term_score(const int* i,const int* j,int N,const int* ptr,const int* idx,int V,const float* C,const float* D,const float* idf,const float* df,const float* prior,int n,float* out){
    for(int k=0;k<N;k++){
        evidence(i[k],j[k],ptr,idx,V,C,D,idf,df,prior,n,out+50*k);
        evidence(j[k],i[k],ptr,idx,V,C,D,idf,df,prior,n,out+50*k+25);
    }
}
