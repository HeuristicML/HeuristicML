// A small monotone phrase-based translator. All model parameters come from bitext.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;
using Words = vector<int>;
using Key = uint64_t;
constexpr int START = 1, END = 2;
constexpr int SRC_LENGTH = 4, TGT_LENGTH = 5, BEAM = 12;

struct Vocab {
    vector<string> text = {"", "<s>", "</s>"};
    unordered_map<string,int> ids;
    vector<Words> read(const string& path) {
        ifstream in(path);
        if (!in) throw runtime_error("Cannot read " + path);
        vector<Words> result;
        string line, w;
        while (getline(in,line)) {
            istringstream stream(line);
            Words sent;
            while (stream >> w) {
                auto [it, fresh] = ids.emplace(w, text.size());
                if (fresh) text.push_back(w);
                sent.push_back(it->second);
            }
            if (sent.empty()) throw runtime_error("Empty input segment");
            result.push_back(move(sent));
        }
        if (text.size() >= (1u<<21)) throw runtime_error("Vocabulary exceeds index limit");
        return result;
    }
};

struct Pair {
    int d, e;
    float forward, reverse;
};

// Two conditional translation tables fitted by EM with a fixed diagonal prior.
// Store the sparse co-occurrence indices once, then reuse them across passes.
struct Align {
    vector<unordered_map<int,int>> ids;
    vector<Pair> pairs;
    vector<int> positions;
    vector<float> prior;
    explicit Align(size_t n) : ids(n) {}

    void fit(const vector<Words>& de, const vector<Words>& en) {
        for (size_t k=0; k<de.size(); ++k) {
            const Words &s=de[k], &t=en[k];
            for (int i=0; i<int(s.size()); ++i) {
                for (int j=0; j<int(t.size()); ++j) {
                    int d=s[i], e=t[j];
                    auto [it, fresh] = ids[d].emplace(e,pairs.size());
                    if (fresh) pairs.push_back({d,e,1,1});
                    positions.push_back(it->second);
                    double distance = abs((i+.5)/s.size() - (j+.5)/t.size());
                    prior.push_back(exp(-4*distance));
                }
            }
        }
        vector<float> f(pairs.size()), r(pairs.size());
        vector<double> fsum(ids.size()), rsum(ids.size());
        for (int pass=0; pass<5; ++pass) {
            fill(f.begin(),f.end(),0);
            fill(r.begin(),r.end(),0);
            fill(fsum.begin(),fsum.end(),0);
            fill(rsum.begin(),rsum.end(),0);
            size_t pos=0;
            for (size_t k=0; k<de.size(); ++k) {
                int m=de[k].size(), n=en[k].size();
                vector<double> row(m,0), col(n,0);
                for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
                    size_t a=pos+i*n+j;
                    const auto& p=pairs[positions[a]];
                    col[j] += p.forward*prior[a];
                    row[i] += p.reverse*prior[a];
                }
                for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
                    size_t a=pos+i*n+j;
                    int u=positions[a];
                    f[u] += pairs[u].forward*prior[a]/col[j];
                    r[u] += pairs[u].reverse*prior[a]/row[i];
                }
                pos += m*n;
            }
            for (size_t u=0; u<pairs.size(); ++u) {
                const Pair& p=pairs[u];
                float extra = p.d==p.e ? 1.f : .001f;
                fsum[p.d] += f[u] += extra;
                rsum[p.e] += r[u] += extra;
            }
            for (size_t u=0; u<pairs.size(); ++u) {
                Pair& p=pairs[u];
                p.forward=f[u]/fsum[p.d];
                p.reverse=r[u]/rsum[p.e];
            }
        }
    }

    // Start from the intersection. Expand to neighboring links from either
    // direction, then fill mutually unaligned positions.
    vector<Words> links(size_t pos, int m, int n) const {
        Words src(m,-1), tgt(n,-1), covered(n);
        vector<float> rows(m), cols(n);
        vector<Words> result(m);
        for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
            size_t a=pos+i*n+j;
            const auto& p=pairs[positions[a]];
            float f=p.forward*prior[a], r=p.reverse*prior[a];
            if (f>cols[j]) {cols[j]=f; tgt[j]=i;}
            if (r>rows[i]) {rows[i]=r; src[i]=j;}
        }
        auto add=[&](int i, int j){result[i].push_back(j); covered[j]=1;};
        for (int i=0; i<m; ++i) if (tgt[src[i]]==i) add(i,src[i]);
        bool grew=true;
        while (grew) {
            grew=false;
            for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
                if ((src[i]!=j && tgt[j]!=i) || (covered[j] && !result[i].empty())) continue;
                bool near=false;
                for (int z=max(0,i-1); z<=min(m-1,i+1); ++z)
                    for (int y:result[z]) if (abs(y-j)<=1) near=true;
                if (near) {add(i,j); grew=true;}
            }
        }
        for (int i=0; i<m; ++i)
            if (result[i].empty() && !covered[src[i]]) add(i,src[i]);
        for (int j=0; j<n; ++j)
            if (!covered[j] && result[tgt[j]].empty()) add(tgt[j],j);
        return result;
    }

    double lexical(const Words& source, const Words& target) const {
        vector<double> fw(target.size(),1e-7);
        double score=0;
        for (int d:source) {
            double rv=1e-7;
            for (size_t j=0; j<target.size(); ++j) {
                auto it=ids[d].find(target[j]);
                if (it==ids[d].end()) continue;
                const Pair& p=pairs[it->second];
                fw[j]=max(fw[j],double(p.forward));
                rv=max(rv,double(p.reverse));
            }
            score += .25*log(rv);
        }
        for (double p:fw) score += .3*log(p);
        return score;
    }
};

// Interpolated absolute discounting with continuation counts at order one.
struct LM {
    struct Context { int total=0, types=0; };
    vector<Context> one;
    vector<int> followers;
    unordered_map<Key,Context> two;
    unordered_map<Key,int> three;

    static Key bigram(int a, int b) {return (Key(a)<<21) | b;}
    static Key trigram(int a, int b, int c) {return (bigram(a,b)<<21) | c;}

    double unigram_size;
    LM(const vector<Words>& target, int size, int train_vocab) : one(size), followers(size), unigram_size(train_vocab) {
        for (const auto& sent:target) {
            int a=START, b=START;
            auto learn=[&](int c) {
                ++one[b].total;
                auto& context=two[bigram(b,c)];
                if (context.total++==0) {++one[b].types; ++followers[c];}
                if (++three[trigram(a,b,c)]==1) ++two[bigram(a,b)].types;
                a=b; b=c;
            };
            ++two[bigram(a,b)].total;
            for (int w:sent) learn(w);
            learn(END);
        }
    }
    static double interpolate(const Context& prefix, int count, double backoff) {
        if (prefix.total==0) return backoff;
        return (max(0.,count-.75)+.75*prefix.types*backoff)/prefix.total;
    }
    double next(int a, int b, int c) const {
        double p=(followers[c]+.01)/(two.size()+.01*unigram_size);
        auto bi=two.find(bigram(b,c));
        p=interpolate(one[b], bi==two.end()?0:bi->second.total, p);
        auto context=two.find(bigram(a,b));
        if (context==two.end()) return log(p);
        auto tri=three.find(trigram(a,b,c));
        return log(interpolate(context->second, tri==three.end()?0:tri->second, p));
    }
};

struct Hash {
    size_t operator()(const Words& phrase) const {
        size_t key=0;
        for (int word:phrase) key=key*1000003+word;
        return key;
    }
};
struct Option {
    Words target;
    double score;
};
struct Translation {
    unordered_map<Words,int,Hash> counts;
    vector<Option> options;
};
using Table = unordered_map<Words,Translation,Hash>;

Table extract(const vector<Words>& de, const vector<Words>& en, const vector<Words>& queries) {
    int vocab=0;
    for (const auto* data:{&de,&en}) for (const auto& sent:*data)
        vocab=max(vocab,*max_element(sent.begin(),sent.end()));
    Align align(vocab+1);
    align.fit(de,en);
    // Materialize only source keys that will be queried. No statistic depends
    // on query order, frequency or the presence of other input sentences.
    Table table;
    for (const auto& sent:queries) for (int i=0; i<int(sent.size()); ++i) {
        Words key;
        for (int j=i; j<min(i+SRC_LENGTH,int(sent.size())); ++j) {
            key.push_back(sent[j]);
            table.try_emplace(key);
        }
    }
    size_t pos=0;
    for (size_t k=0; k<de.size(); ++k) {
        const auto &s=de[k], &t=en[k];
        int m=s.size(), n=t.size();
        auto links=align.links(pos,m,n);
        pos+=m*n;
        Words left(n,m), right(n,-1);
        for (int i=0; i<m; ++i) for (int j:links[i]) {
            left[j]=min(left[j],i);
            right[j]=max(right[j],i);
        }
        for (int i=0; i<m; ++i) {
            Words key;
            int l=n, r=-1;
            for (int j=i; j<min(m,i+SRC_LENGTH); ++j) {
                key.push_back(s[j]);
                auto found=table.find(key);
                if (found==table.end()) break;
                for (int y:links[j]) {l=min(l,y); r=max(r,y);}
                if (r<0) continue;
                if (r-l+1>TGT_LENGTH) break;
                bool consistent=true;
                for (int y=l; y<=r; ++y)
                    if (left[y]<i || right[y]>j) consistent=false;
                if (!consistent) continue;
                for (int a=l; a>=0 && r-a<TGT_LENGTH && (a==l || right[a]<0); --a)
                    for (int b=r; b<n && b-a<TGT_LENGTH && (b==r || right[b]<0); ++b)
                        ++found->second.counts[Words(t.begin()+a,t.begin()+b+1)];
            }
        }
    }
    for (auto& [src,entry]:table) {
        int total=0;
        for (const auto& kv:entry.counts) total+=kv.second;
        for (const auto& [tgt,count]:entry.counts) {
            double score=log(double(count)/(total+5)) + align.lexical(src,tgt);
            entry.options.push_back({tgt,score});
        }
        entry.counts={};
        auto& opts=entry.options;
        sort(opts.begin(),opts.end(),[](const Option& a, const Option& b) {
            return a.score!=b.score ? a.score>b.score : a.target<b.target;
        });
        if (opts.size()>12) opts.resize(12);
        if (src.size()==1 && opts.empty()) opts.push_back({src,-5.});
    }
    return table;
}

struct State {
    double score;
    int a,b;
    const State* prev;
    const Words* words;
};
void insert_state(vector<State>& beam, State cand) {
    if (beam.size()==BEAM && cand.score<=beam.back().score) return;
    size_t i=0;
    while (i<beam.size() && !(beam[i].a==cand.a && beam[i].b==cand.b)) ++i;
    if (i<beam.size() && beam[i].score>=cand.score) return;
    if (i==beam.size()) {
        if (i==BEAM) --i;
        else beam.emplace_back();
    }
    while (i && cand.score>beam[i-1].score) {beam[i]=beam[i-1]; --i;}
    beam[i]=cand;
}

Words decode(const Words& sent, const Table& table, const LM& lm) {
    const int n=sent.size();
    vector<vector<State>> beams(n+1);
    beams[0].push_back({0,START,START,nullptr,nullptr});
    for (int i=0; i<n; ++i) {
        Words key;
        for (int j=i; j<min(n,i+SRC_LENGTH); ++j) {
            key.push_back(sent[j]);
            for (const auto& opt:table.at(key).options) {
                for (const auto& state:beams[i]) {
                    int a=state.a, b=state.b;
                    double value=state.score+opt.score;
                    for (int c:opt.target) {
                        value += 2.3 + .55*lm.next(a,b,c);
                        a=b; b=c;
                    }
                    if (j+1==n) value+=.55*lm.next(a,b,END);
                    insert_state(beams[j+1],{value,a,b,&state,&opt.target});
                }
            }
        }
    }
    Words output;
    for (const State* st=&beams.back().front(); st->prev; st=st->prev) {
        output.insert(output.end(),st->words->rbegin(),st->words->rend());
    }
    reverse(output.begin(),output.end());
    return output;
}

int main(int argc, char** argv) {
    if (argc!=3) return 2;
    Vocab vocab;
    auto de=vocab.read(string(argv[1])+"/source.de");
    auto en=vocab.read(string(argv[1])+"/reference.en");
    if (de.size()!=en.size() || de.empty()) throw runtime_error("Invalid bitext");
    int train_vocab=vocab.text.size();
    auto queries=vocab.read(string(argv[2])+"/source.de");
    auto table=extract(de,en,queries);
    LM lm(en,vocab.text.size(),train_vocab);
    for (const auto& query:queries) {
        bool first=true;
        for (int id:decode(query,table,lm)) {
            if (!first) cout << ' ';
            cout << vocab.text[id];
            first=false;
        }
        cout << '\n';
    }
}
