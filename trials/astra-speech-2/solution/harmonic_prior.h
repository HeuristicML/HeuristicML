#pragma once
// Pitch synchronous phase estimates. Biphase statistics for each side
// of a mixture, and adjacent-frame coherence with a common base phase step.
constexpr int NH=10;
struct Partial {
 C coeff=0,unit=0,rot=0,glottal=0;
 float quality=0,weight=0,follow=0,log=0,amp=0;
};
struct HarmSeries {Partial p[NH+1];};
struct Priors {
 C local[K]={},phase[K]={},doublephase[K]={},vocal[K]={};float mass[K]={},estimate[K]={};C predictive[K]={};
};
struct PhasePred {
 vector<array<Priors,2>> p;
 void build(const Mix&m,const vector<BinFrame>&fr,const TemporalFit&tf,const vector<HarmPair>&tr,int k){
  p.resize(m.T);
  vector<HarmSeries> z(m.T);
  C glbio[NH+1][NH+1]={};
  float powband[NH+1]={},powweight[NH+1]={};
  C bio[NH+1][NH+1]={};float bw[NH+1][NH+1]={};
  for(int t=0;t<m.T;t++){
   auto &h=tr[t].s[k];auto &s=z[t];
   for(int n=1;n<=min(int(h.lines.size()),NH);n++){
    auto&r=h.lines[n-1];auto&a=s.p[n];C cx=0,y=0;
    for(int i=r.lo;i<=r.hi;i++){
     cx+=conj(r.v[i-r.lo])*tf.fit[t].part[k][i];
     y+=conj(r.v[i-r.lo])*fr[t].Y[i];
    }
    C b=.5f*(r.dot+(1.f-2*k)*y)/(r.norm2+.0001f);
    C c=cx/(r.norm2+.0001f);
    a.coeff=.55f*c+.45f*b;
    float amp=mag(a.coeff);
    a.unit=a.coeff/(amp+.00001f);
    float err=mag(b-c);float alt=mag(a.coeff-r.dot/(r.norm2+.0001f));
    a.weight=amp/(amp+.6f*err+.3f*alt+.005f);
    a.quality=a.weight*h.p;
   }
   float amps[HARM];
   for(int i=0;i<HARM;i++)amps[i]=loga(mag(s.p[min(NH,1+max(i,1))].coeff)+.003f);
   for(int i=1;i<=NH;i++){
    float phi=0;
    if(i<=8)for(int k=0;k<HARM;k++)phi+=phasefix.kernel[i-1][k]*amps[k];
    s.p[i].glottal=s.p[i].unit*polar(1.f,-.63f*phi);
    powband[i]+=h.p*mag(s.p[i].coeff);powweight[i]+=h.p;
   }
   for(int i=1;i<=NH;i++)for(int j=1;j+i<=NH;j++){
    auto &a=s.p[i],&b=s.p[j],&d=s.p[i+j];
    float w=a.weight*b.weight*d.weight*h.p;
    glbio[i][j]+=a.glottal*b.glottal*conj(d.glottal)*w;
    bw[i][j]+=w;bio[i][j]+=a.unit*b.unit*conj(d.unit)*w;
   }
   if(t>0){
    auto &g=tr[t-1].s[k];float step=.5f*(g.hz+h.hz)*(2*pi*H/sr);
    auto &u=z[t-1];
    C r[NH+1];float pw[NH+1],sum=0;
    for(int i=1;i<=NH;i++){
     auto &a=s.p[i],&b=u.p[i];
     pw[i]=sqrtf(a.weight*b.weight)*sqrtf(mag(a.coeff)*mag(b.coeff));
     r[i]=a.unit*conj(b.unit)*pw[i];sum+=pw[i];
    }
    float hi[NH+1];C best[NH+1];
    for(auto&v:hi)v=-1.e20f;
    for(int b=-7;b<=7;b++){
     float offset=b*.088f;
     C lambda=polar(1.f,step+offset);
     C q(1,0);float obj=0,f[NH+1];
     for(int j=1;j<=NH;j++){
      q*=lambda;f[j]=dot(q,r[j]);obj+=f[j];
     }
     for(int j=1;j<=NH;j++){
      float cost=obj-f[j]*.8f-sq(offset)*(.50f*sum+.08f);
      if(cost>hi[j])hi[j]=cost,best[j]=lambda;
     }
    }
    for(int j=1;j<=NH;j++){
     auto&a=s.p[j];a.rot=1.f;for(int i=0;i<j;i++)a.rot*=best[j];
     a.follow=closeness((g.g-h.g)/15)*sqrtf(h.p*g.p);
    }
   }
  }
  for(int i=1;i<=NH;i++)for(int j=1;i+j<=NH;j++){bio[i][j]/=bw[i][j]+3.f;glbio[i][j]/=bw[i][j]+6.f;}
  // Non-parametric estimates of typical harmonic amplitude given the
  // other observed harmonics and pitch, leaving the predicted one out.
  for(auto&s:z)for(int j=1;j<=NH;j++){
   auto&a=s.p[j];a.amp=mag(a.coeff);a.log=loga(a.amp+.006f);
  }
  constexpr int nFit=6;
  vector<array<float,nFit+1>> predamp(m.T);
  for(int t=0;t<m.T;t++)if(tr[t].s[k].p>.04f){
   float g=tr[t].s[k].g;
   float pw[nFit+1]={},wt[nFit+1]={};
   for(int b=0;b<m.T;b+=2){
    auto &l=tr[b].s[k];if(abs(t-b)<=2||l.p<.12f||abs(g-l.g)>63)continue;
    float wg=sq(l.p)*closeness((g-l.g)/16);
    float part[NH+1]={},all=0;
    for(int j=1;j<=NH;j++){
     auto&x=z[t].p[j];auto &y=z[b].p[j];
     part[j]=min(7.f,sq(x.log-y.log))*x.weight*.13f;
     all+=part[j];
    }
    for(int j=1;j<=nFit;j++){
     auto&u=z[b].p[j];
     float q=1.f+all-part[j];q=wg*(.25f+u.weight)/(q*q*q*q);
     pw[j]+=q*u.amp;wt[j]+=q;
    }
   }
   for(int j=1;j<=nFit;j++)predamp[t][j]=(pw[j]+.04f*powband[j]/(powweight[j]+.01f))/(wt[j]+.04f);
  }
  for(int t=0;t<m.T;t++){
   auto &h=tr[t].s[k];auto &pred=p[t][k];auto&s=z[t];
   for(int n=1;n<=min(int(h.lines.size()),NH);n++){
    auto &line=h.lines[n-1];
    C ph=0;float qw=.5f;
    for(int i=1;i+n<=NH;i++)if(i!=n){
     auto &a=s.p[i],&b=s.p[i+n];
     float w=a.weight*b.weight;ph+=conj(a.unit)*b.unit*bio[i][n]*w;qw+=w*.6f;
    }
    for(int i=1;i<n;i++){
     auto &a=s.p[i],&b=s.p[n-i];
     float w=a.weight*b.weight;ph+=a.unit*b.unit*conj(bio[i][n-i])*w;qw+=w*.6f;
    }
    ph/=qw;
    C loc=0,guess=0;float wt=.048f,tot=0;
    for(int dir:{-1,1}){
     C q=1;float travel=1;
     for(int d=1;d<=3;d++){
      int i=t+dir*d;if(i<0||i>=m.T)break;
      auto &step=z[dir==1?i:i+1].p[n];q*=dir==1?conj(step.rot):step.rot;
      travel*=step.follow;
      auto &a=z[i].p[n];
      float w=travel*(.12f+.88f*a.weight)/(d*d);
      float up=.015f,down=.015f;
      for(int j=1;j<=NH;j++)if(j!=n){
       float conf=s.p[j].weight*z[i].p[j].weight;
       up+=conf*s.p[j].amp;down+=conf*z[i].p[j].amp;
      }
      float scale=clip(up/down,.23f,2.2f);
      guess+=w*q*a.coeff*scale;
      loc+=w*q*a.coeff;wt+=w;tot+=w*mag(a.coeff);
     }
    }
    loc/=wt;tot/=wt;guess/=wt;
    C dp=0,gl=0; float ww=.15f;
    if(n*2<=NH)dp=s.p[n*2].quality*s.p[n*2].unit*bio[n][n];
    for(int i=1;i+n<=min(NH,8);i++){
     auto &a=s.p[i],&b=s.p[i+n];float w=a.weight*b.weight;
     C c=glbio[i][n];float v=w*norm(c);
     gl+=c*conj(a.glottal)*b.glottal*v;ww+=v;
    }
    for(int i=1;i<n&&n<=8;i++){
     auto&a=s.p[i],&b=s.p[n-i];float w=a.weight*b.weight;
     C c=conj(glbio[i][n-i]);float v=w*norm(c);
     gl+=c*a.glottal*b.glottal*v;ww+=v;
    }
    gl=gl*(s.p[n].unit*conj(s.p[n].glottal))/ww;
    gl*=powband[n]/(powweight[n]+.01f);
    for(int j=line.lo;j<=line.hi;j++){
     auto v=line.v[j-line.lo];if(n<=nFit)pred.estimate[j]+=predamp[t][n]*mag(v);
     pred.predictive[j]+=guess*v;
     pred.phase[j]+=ph*v;pred.local[j]+=loc*v;pred.mass[j]+=tot*mag(v);pred.doublephase[j]+=dp*v*v;pred.vocal[j]+=gl*v;
    }
   }
  }
 }
 void features(Feat&z,const Mix&m,int t,int k,float sign,Reg&lr,Reg&li)const{
  C x=m.frames[t].X[k];float amp=mag(x);C w=conj(x)/(amp+.000001f);
  C v[2]={},q[2]={},y[2]={},dp[2]={};float wt[2],prob[2];C cg[2];
  for(int d=0;d<2;d++){
   auto&h=p[t][d^(sign<0)];v[d]=w*h.local[k]/(amp+.000001f);q[d]=w*h.phase[k];wt[d]=h.mass[k];y[d]=w*h.vocal[k]/(amp+.001f);dp[d]=w*w*h.doublephase[k];
   prob[d]=h.estimate[k];cg[d]=w*h.predictive[k]/(amp+.0001f);
   z.add(real(v[d]),-.7,1.5);z.sym(imag(v[d]),.28);z.pos(mag(v[d]),.4);
   z.sym(real(q[d]),.14);z.sym(imag(q[d]),.14);z.pos(mag(q[d]),.18);
   z.pos(wt[d]/(amp+.0001f),.6);
  }
  C a=v[0]-v[1],b=q[0]-q[1];
  z.add(real(a),-1.6,1.6);z.sym(imag(a),.36);z.sym(real(b),.17);z.sym(imag(b),.17);
  z.add(rel(wt[0],wt[1]),-1,1);z.add(rel(mag(v[0]),mag(v[1]),.025f),-1,1);
  for(int j=0;j<2;j++){
   z.sym(real(y[j]),.25);z.sym(imag(y[j]),.2);z.pos(mag(y[j]),.5);
   z.sym(real(dp[j]),.25);z.sym(imag(dp[j]),.19);
  }
  C g=y[0]-y[1],dph=dp[0]-dp[1],s=v[0]+v[1],r=a*conj(s)/(norm(s)+.1f);
  z.add(real(r),-1.6,1.6);z.sym(imag(r),.3);
  z.sym(real(g),.5);z.sym(imag(g),.35);z.sym(imag(dph),.35);
  // Resolve two components constrained to the estimated phase directions.
  C u[2]={};for(int j=0;j<2;j++)u[j]=(v[j]+.52f*q[j])/(mag(v[j])+.3f);
  float det=imag(u[0]*conj(u[1]));C pair=(u[0]*imag(u[1])+u[1]*imag(u[0]))*(-det/(.1f+det*det));
  z.sym(real(pair),.5);z.sym(imag(pair),.3);
  C c=cg[0]-cg[1];
  for(int j=0;j<2;j++){
   z.pos(prob[j],.1f);z.pos(prob[j]/amp,.65f);z.pos(prob[j]/(wt[j]+.00001f),1.f);
   z.add(real(cg[j]),-.7,1.5);z.sym(imag(cg[j]),.23);
  }
  z.add(real(c),-1.6,1.6);z.sym(imag(c),.36);
  z.add(rel(prob[0],prob[1]),-1,1);
  z.add(rel(prob[0]*wt[0],prob[1]*wt[1],.0001f),-1,1);
  lr[5]=real(.45f*a+.55f*c);lr[11]=real(b);li[4]=imag(.45f*a+.55f*c);li[9]=imag(b);
  lr[12]=real(g);lr[13]=real(r);lr[14]=real(pair);lr[15]=real(dph);
  li[12]=imag(g);li[13]=imag(r);li[14]=imag(pair);li[15]=imag(dph);
 }
};
