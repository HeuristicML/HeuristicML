#include "model.h"
#include "reorder.h"

Bytes readFile(const char* name){
 FILE* f=fopen(name,"rb");check(f);fseek(f,0,SEEK_END);long size=ftell(f);rewind(f);
 Bytes s(size); check(fread(s.data(),1,s.size(),f)==s.size());fclose(f);return s;
}
void writeFile(const char* name,const Bytes &s){
 FILE* f=fopen(name,"wb");check(f); check(fwrite(s.data(),1,s.size(),f)==s.size());fclose(f);
}
int main(int argc,char** argv){
  check(argc>=4);bool enc=argv[1][0]=='e';
  Bytes text;
  FILE* f=fopen(argv[enc?3:2],enc?"wb":"rb");check(f);
  u32 len; Reorder reorder;
  if(enc){
    auto in=readFile(argv[2]);
    text=filterIn(in);reorder.encode(text,f);len=text.size();fwrite(&len,1,4,f);
  }else {reorder.read(f);check(fread(&len,1,4,f)==4);text.resize(len);}
  Bytes src; if(enc){swap(src,text);text.resize(len);}
  eng.begin();Coder coder(enc,f);
  u64 tstart=__rdtsc();
  u64 bitcount=0;
  for(int i=0;i<len;i++){
    predictor.begin(text.data(),i);
    int node=0;
    while(node<256){
      if(node==1&&lower(predictor.b.c)){node=tree.next[1][0];continue;}
      int p=predictor.point(node);
      int bit=coder.code(enc?tree.branch[0][node][src[i]]-1:0,p);
      predictor.update(bit,p);
      node=tree.next[node][bit];++bitcount;
    }
    text[i]=node-256;
    predictor.done(text.data(),i);
    if((i+1)%1000000==0||i+1==len){
      fprintf(stderr,"%d %.5f t=%.3f B %lld dense %d nt %d",i+1,coder.size*8./(i+1),(__rdtsc()-tstart)/2.7e9,(long long)bitcount,store.nf,store.nt);
      fprintf(stderr,"\n");
    }
  }
  fprintf(stderr,"TSC sec %.3f\n",(__rdtsc()-tstart)/2.7e9);eng.finish();coder.finish();fclose(f);
  if(!enc){reorder.decode(text);writeFile(argv[3],filterOut(text));}
}
