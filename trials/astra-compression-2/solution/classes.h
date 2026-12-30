// Distributional clustering of frequent word types. Count neighborhoods
// relative to a compact set of anchors. Group with weighted Lloyd clustering
// in Hellinger geometry; send the finite group indices to the decoder.
struct Classes {
    static constexpr int A=448,D=A*2+16;
    using Profile=array<float,D>;
    static constexpr int bits=7, K=1<<bits, mincount=12;
    static constexpr float cap=.6f, weight=.44f;
    int domain(int c){
        if(c<Dic)return c>=128&&c<Cap?128+shape(c):c;
        return c<Dic+160?c:Dic+160+min(20,logBucket(c-Dic));
    }
    static float distance(const Profile& a,const Profile& b){
        float sum=0;
        for(int i=0;i<D;++i){float d=a[i]-b[i];sum+=d*d;}return sum;
    }
    vector<int> learn(const Tokens &data,int n){
        vector<Profile> vec(n);
        vector<int> count(n);
        auto iscap=[](int x){return x>=Cap&&x<Dic;};
        int N=data.size();
        for(int j=0;j<N;++j){
            int c=data[j]-Dic;
            if(c<0||c>=n)continue;
            int b=j?data[j-1]:0;
            int before=iscap(b)?(j>=2?data[j-2]:0):b;
            int a=j+1<N?data[j+1]:0;
            int after=iscap(a)?(j+2<N?data[j+2]:0):a;
            auto &v=vec[c];
            ++count[c];
            v[domain(before)]+=1.f;
            v[A+domain(after)]+=1.f;
            v[2*A+(iscap(b)?b-Cap+1:0)]+=cap;
            v[2*A+5+int(iscap(a))]+=.18f;
        }
        vector<float> wt(n),nearest(n,100.f);
        vector<int> group(n);
        for(int i=0;i<n;++i){
            wt[i]=powf(max(1,count[i]),weight);
            float scale=1.f/max(1,count[i]);
            for(auto &t:vec[i])t=sqrtf(t*scale);
        }
        vector<Profile> centers;
        for(int k=0;k<K;++k){
            int x=max_element(nearest.begin(),nearest.end())-nearest.begin();
            centers.push_back(vec[x]);
            for(int i=0;i<n;++i)nearest[i]=min(nearest[i],sqrtf(wt[i])*distance(vec[i],centers.back()));
        }
        for(int r=0;r<16;++r){
            vector<Profile> totals(K);vector<float> freq(K);
            int moved=0;
            for(int i=0;i<n;++i){
                float best=1e20;int v=0;
                for(int k=0;k<K;++k){
                    float s=distance(vec[i],centers[k]);
                    if(s<best){v=k;best=s;}
                }
                if(v!=group[i])++moved;
                group[i]=v;
                auto &sum=totals[v];
                freq[v]+=wt[i];
                for(int j=0;j<D;++j)sum[j]+=vec[i][j]*wt[i];
            }
            if(!moved)break;
            for(int k=0;k<K;++k)if(freq[k]>0){float t=1.f/freq[k];for(int j=0;j<D;++j)centers[k][j]=totals[k][j]*t;}
        }
        {
            // Reassign to categorical profiles by smoothed log likelihood
            for(auto &v:vec)for(auto &p:v)p*=p;
            vector<float> mass(K);
            Profile bg{};float total=0;
            for(int i=0;i<n;++i){
                for(int j=0;j<D;++j)bg[j]+=vec[i][j]*wt[i];
                total+=wt[i];
            }
            for(float &b:bg)b=b/total+.0001f;
            for(int r=0;r<12;++r){
                vector<Profile> means(K);
                fill(mass.begin(),mass.end(),0);
                for(int i=0;i<n;++i){
                    auto& c=means[group[i]];
                    mass[group[i]]+=wt[i];
                    for(int j=0;j<D;++j)c[j]+=vec[i][j]*wt[i];
                }
                float prior=.3f*total/K;
                vector<Profile> likelihood(K);
                for(int k=0;k<K;++k){
                    float f=prior*.2f;
                    float norm=1.f/(mass[k]+f);
                    for(int j=0;j<D;++j){
                        float v=(means[k][j]+f*bg[j])*norm;
                        likelihood[k][j]=logf(v);
                        centers[k][j]=sqrtf(v);
                    }
                }
                int moved=0;
                for(int i=0;i<n;++i){
                    int g=0;float best=-1e20f;
                    for(int k=0;k<K;++k){
                        float score=0;
                        for(int j=0;j<D;++j)score+=vec[i][j]*likelihood[k][j];
                        if(score>best){best=score;g=k;}
                    }
                    moved+=g!=group[i];group[i]=g;
                }
                if(!moved)break;
            }
        }
        // Order clusters to keep nearby classes close on the coding tree.
        vector<int> order(K,-1);int x=group[0];
        for(int i=0;i<K;++i){
            order[x]=i;
            float best=1e20;int v=0;
            for(int j=0;j<K;++j)if(order[j]<0){float d=distance(centers[x],centers[j]);if(d<best){v=j;best=d;}}
            x=v;
        }
        for(auto &g:group)g=order[g];
        return group;
    }
    void process(Coder& coder,const Tokens& data,vector<Alphabet::Token>& sym,vector<int>& order,int cut){
        int n=0;
        for(int c=Dic;c<(int)sym.size();++c){
            if(massFor(sym[c].quant)<mincount||n>=48000)break;
            ++n;
        }
        if(n<K)return;
        vector<int> group=coder.dec?vector<int>(n):learn(data,n);
        struct Hit{int n[2];};
        vector<Hit> stats(K*64);
        for(int c=Dic;c<(int)sym.size();++c){
            int g=K;
            if(c<Dic+n){
                int src=group[c-Dic];
                int suffix=1+int(sym[c].back&31);
                int id=1;
                for(int j=bits-1;j>=0;--j){
                    auto &a=stats[id],&b=stats[suffix*K+id];
                    float p=(a.n[1]+1.f)/(a.n[0]+a.n[1]+2.f);
                    float count=14;
                    float s=(b.n[1]+count*p)/(b.n[0]+b.n[1]+count);
                    int y=coder.bit((src>>j)&1,clamp(int(s*(1<<22)),1,(1<<22)-1));
                    ++a.n[y];++b.n[y];id=id*2+y;
                }
                g=id-K;
            }
            sym[c].group=g+1;
        }
        stable_sort(order.begin()+cut,order.end(),[&](int a,int b){return sym[a].group<sym[b].group;});
        fprintf(stderr,"classes: %d tokens -> %d classes at %.2fs\n",n,K,timer());
    }
};
