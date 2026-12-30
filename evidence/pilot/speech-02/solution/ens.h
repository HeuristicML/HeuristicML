#pragma once
#include "fine.h"
#include "polish.h"
// Only the mono waveform and frozen classical models are used from here.
VF infer(Wave &w,int len){
 Fourier::window(len);
 Clip a(w);
 pitches(a);                                         // frame pitch probabilities
 Track track(a);
 auto y=masks(a,track);                               // local peak groups
 auto b=makeframes(a,y,false);
 Links L(a,track,b,y,nullptr,false);                   // temporal affinities
 Neighbors D(L,a);
 Scene s(a,track,b,y,D,4);                            // pooled voice descriptors
 Graph M=global(s,0,nullptr,false);                    // nonlocal affinities
 Estimate o(s,M,D);                                   // signed graph consensus
 auto R=refine(a,track,b,y,D,o,nullptr,false);         // contours and activity
 auto Y=polish(a,track,b,y,s,M,D,o,R,nullptr);         // condition on voice profiles
 auto z=fine(a,b,y,o,Y,nullptr,false,false);           // phase-sensitive complex masks
 // The imaginary forest is strongly shrunk towards zero. Compensate before OLA.
 for(auto&u:z)for(auto&v:u.b)v=Z(clip(v.real()*1.008f,-1.085f,1.085f),v.imag()*4.35f);
 return synthesis(a,z);
}
void alignd(const Wave&w,VF&z,const VF&x){
 double prod=0;for(int i=0;i<w.len;i++)prod+=(z[i]-.5f*w.x[i])*(x[i]-.5f*w.x[i]);
 if(prod<0)for(int i=0;i<w.len;i++)z[i]=w.x[i]-z[i];
}
