#pragma once
#include "base.h"
// A ridge predictor of output length, for calibration
inline vector<float> estimated_lengths(const Corpus& c){
 Str words,ids(c.fc.size(),1);
 for(U i=4;i<c.fc.size();i++)if(c.fc[i]>=120)words.push_back(i);
 sort(words.begin(),words.end(),[&](U a,U b){return c.fc[a]>c.fc[b];});
 int n=min(1200,int(words.size()))+2;
 for(int i=2;i<n;i++)ids[words[i-2]]=i;
 vector<vector<double>> m(n,vector<double>(n+1));
 for(int i=0;i<n;i++)m[i][i]=20.;
 for(U l=0;l<c.src.size();l++){
  auto& s=c.src[l];double z=1./(12+s.size());
  double target=int(c.tgt[l].size())-int(s.size());
  Str row={0,1};for(auto w:s)row.push_back(ids[w]);
  for(auto i:row){for(auto j:row)m[i][j]+=20*z;m[i][n]+=target*20*z;}
 }
 for(int i=0;i<n;i++){
  double z=m[i][i];for(int k=i;k<=n;k++)m[i][k]/=z;
  for(int j=i+1;j<n;j++){
   double w=m[j][i];
   for(int k=i;k<=n;k++)m[j][k]-=w*m[i][k];
  }
 }
 for(int i=n-1;i>=0;i--)for(int j=i+1;j<n;j++)m[i][n]-=m[i][j]*m[j][n];
 vector<float> pred;
 for(auto& s:c.test){double v=s.size()+m[0][n]+m[1][n];for(U w:s)v+=m[ids[w]][n];pred.push_back(v);}
 return pred;
}
