// Adapted from the user-supplied royalacecat/Wang Jakie graph-search sources.
#include <tuple>

#include <cmath>
#include "common.inc"
#include "compact.inc"
#include "cross.inc"
#include "cache_lookup.inc"
#include "cache_perturb.inc"
    bool rotate(Graph& g,size_t cap) {
        std::vector<Value> original;
        if(!order_for(g,targets,original))return false;
        g=live_only(g,original);
        std::unordered_map<Value,int> uses;
        for(Value t:targets)++uses[t];
        for(auto [v,r]:g)if(r.op){++uses[r.a];++uses[r.b];}
        std::vector<Value> vals=original;
        vals.insert(vals.end(),starts.begin(),starts.end());
        std::shuffle(vals.begin(),vals.end(),rng);
        lookup.prepare(vals,limit);
        std::vector<Value> roots=original;
        std::shuffle(roots.begin(),roots.end(),rng);
        int scanned=0;
        for(Value v:roots){
            std::unordered_set<Value> cut{v};
            std::vector<Value> changed;
            auto clear=[&](auto&& self,Value x)->void{
                changed.push_back(x);if(--uses[x]||!g.at(x).op)return;
                cut.insert(x);auto r=g.at(x);self(self,r.a);self(self,r.b);
            };
            auto old=g.at(v);
            clear(clear,old.a);clear(clear,old.b);
            for(Value x:changed)++uses[x];
            if(cut.size()<3)continue;
            std::unordered_set<Value> banned=cut,leaves;
            for(Value x:cut)for(Value a:{g.at(x).a,g.at(x).b})if(!cut.count(a))leaves.insert(a);
            for(Value x:original){auto r=g.at(x);if(banned.count(r.a)||banned.count(r.b))banned.insert(x);}
            std::vector<Value> fixed;
            for(Value x:vals)if(!banned.count(x))fixed.push_back(x);
            std::stable_partition(fixed.begin(),fixed.end(),[&](Value x){return leaves.count(x);});
            if(fixed.empty())continue;
            auto maker=[&](Value x,Recipe& answer){
                return !g.count(x) && lookup.first(x,[&](Recipe r){return g.count(r.a)&&g.count(r.b)&&!banned.count(r.a)&&!banned.count(r.b);},answer);
            };
            auto accept=[&](Value a,Recipe ra,Value b,Recipe rb,Recipe end){
                if(a==b||a==v||b==v)return false;
                g[a]=ra;g[b]=rb;g[v]=end;
                std::vector<Value> live;
                if(order_for(g,targets,live)&&live.size()<=cap){g=live_only(g,live);return true;}
                g.erase(a);g.erase(b);g[v]=old;return false;
            };
            auto balanced=[&]() {
                int tests=0;
                int width=std::min<int>(fixed.size(),24);
                std::vector<Value> temp;
                for(int i=0;i<width;i++)for(int j=0;j<=i;j++){
                    Value aa=std::max(fixed[i],fixed[j]),bb=std::min(fixed[i],fixed[j]);
                    for(char op:{'+','-','*','/'}) {
                        Value h=calculate(op,aa,bb);
                        if(h&&!g.count(h)&&lookup.contains(h))temp.push_back(h);
                    }
                }
                std::shuffle(temp.begin(),temp.end(),rng);
                for(Value a:temp)for(auto end:inverses(v,a)){
                    Value b=end.a==a?end.b:end.a;
                    Recipe ra,rb;
                    if(a!=b&&maker(b,rb)&&maker(a,ra)){
                        if(accept(a,ra,b,rb,end))return true;
                        if(++tests>=12)return false;
                    }
                }
                return false;
            };
            auto chain=[&](){
                int width=std::min<int>(fixed.size(),32),tested=0;
                for(int i=0;i<width;i++)for(auto end:inverses(v,fixed[i])){
                    Value b=end.a==fixed[i]?end.b:end.a;
                    if(g.count(b))continue;
                    for(int j=0;j<width;j++)for(auto rb:inverses(b,fixed[j])){
                        Value a=rb.a==fixed[j]?rb.b:rb.a;
                        Recipe ra;
                        if(a!=b&&maker(a,ra)){
                            if(accept(a,ra,b,rb,end))return true;
                            if(++tested>=12)return false;
                        }
                    }
                }
                return false;
            };
            if((rng()%2)?(balanced()||chain()):(chain()||balanced()))return true;
            if(++scanned>=12)break;
        }
        return false;
    }
    // New archive controller layered on the credited incremental graph search.
    using Signature=std::vector<std::tuple<Value,char,Value,Value>>;
    Signature signature(const Graph& g) const {
        Signature out;
        for(auto [v,r]:g) if(r.op) {
            if((r.op=='+'||r.op=='*')&&r.a>r.b)std::swap(r.a,r.b);
            out.emplace_back(v,r.op,r.a,r.b);
        }
        std::sort(out.begin(),out.end());return out;
    }
    int distance(const Signature& a,const Signature& b)const {
        size_t i=0,j=0;int result=0;
        while(i<a.size()&&j<b.size()) {
            if(a[i]==b[j]){++i;++j;}
            else if(a[i]<b[j]){++i;++result;}
            else{++j;++result;}
        }
        return result+int(a.size()-i+b.size()-j);
    }
    Tape improve(const std::vector<Tape>& tapes) {
        Tape best=tapes.front();Graph champion=graph_from(best),trial=champion;
        Tape normalized;
        if(compile(champion,normalized)&&normalized.size()<best.size())best=normalized;
        std::vector<Graph> pool;std::vector<Signature> keys;
        size_t protected_count=0;
        int neutral_generated=0,neutral_retained=0,duplicates=0,last_gain=0;
        auto offer=[&](const Graph& raw,bool trusted=false) {
            std::vector<Value> live;
            if(!order_for(raw,targets,live)||(!trusted&&live.size()>best.size()+3))return false;
            Graph g=live_only(raw,live);Signature key=signature(g);
            if(key==signature(champion)||std::find(keys.begin(),keys.end(),key)!=keys.end()) {
                ++duplicates;return false;
            }
            Tape check;
            if(!trusted&&!compile(g,check))return false;
            pool.push_back(std::move(g));keys.push_back(std::move(key));
            if(pool.size()>16) {
                auto champ=signature(champion);
                size_t victim=protected_count;double quality=1e100;
                for(size_t i=protected_count;i<pool.size();++i) {
                    int near=distance(keys[i],champ);
                    for(size_t j=0;j<pool.size();++j)if(i!=j)near=std::min(near,distance(keys[i],keys[j]));
                    int extra=std::max(0,int(keys[i].size())-int(best.size()));
                    double score=double(near)/(1+extra);
                    if(score<quality){quality=score;victim=i;}
                }
                bool retained=victim!=pool.size()-1;
                pool.erase(pool.begin()+victim);keys.erase(keys.begin()+victim);
                return retained;
            }
            return true;
        };
        // A valid donor tape may recompute a value. Its value-deduplicated graph
        // can require more live registers, but its recipes still help crossover.
        // Keep these externally replayed donors; compile every emitted child.
        for(size_t i=1;i<tapes.size()&&i<=4;++i)offer(graph_from(tapes[i]),true);
        protected_count=pool.size();
        if(!pool.empty()) {
            Graph better;
            if(crossover(champion,pool,better,best)){champion=better;trial=better;}
        }
        for(int turn=0;turn<rounds;++turn) {
            if(turn%9==0)trial=champion;
            else if(turn%9==5&&!pool.empty())trial=pool[rng()%pool.size()];
            std::shuffle(targets.begin(),targets.end(),rng);
            size_t cap=best.size()+((turn%9==1||turn%9==2)?2:turn%9<=5?1:0);
            if(turn-last_gain>=64 && turn%32<2)cap=best.size()+3;
            perturb(trial,cap,3+rng()%8);rotate(trial,cap);
            Tape candidate;
            if(!compile(trial,candidate)||candidate.size()>cap){trial=champion;continue;}
            if(candidate.size()<best.size()){best=candidate;champion=trial;last_gain=turn;}
            std::vector<Graph> neutral;
            bool harvest=max_neighbors>0 && turn%16==15;
            knockout(trial,candidate,nullptr,harvest?&neutral:nullptr,harvest?max_neighbors:0);
            if(candidate.size()<best.size()){best=candidate;champion=trial;last_gain=turn;}
            if(candidate.size()<=best.size()+2)offer(trial,true);
            neutral_generated+=int(neutral.size());
            for(const auto& g:neutral)if(offer(g))++neutral_retained;
            // Occasionally walk directly from a legal neutral scaffold instead
            // of only using it in a later value-pool crossover.
            if(!neutral.empty()&&turn%32==31) {
                const auto& g=neutral[rng()%neutral.size()];Tape check;
                if(compile(g,check)&&check.size()<=best.size()+2)trial=g;
            }
            if(turn%5==4&&pool.size()>=3) {
                Graph better;
                if(crossover(champion,pool,better,best)){champion=better;trial=better;last_gain=turn;}
            }
        }
        std::cerr<<"neutral_generated="<<neutral_generated<<" retained="<<neutral_retained
                 <<" duplicate_rejections="<<duplicates<<" archive="<<pool.size()<<'\n';
        // Export a small legal plateau archive for independent Python replay.
        // This runs after all score search and does not change the returned best.
        std::vector<std::pair<int,size_t>> ranking;
        auto champ_key=signature(champion);
        for(size_t i=protected_count;i<pool.size();++i)
            ranking.emplace_back(-distance(keys[i],champ_key),i);
        std::sort(ranking.begin(),ranking.end());int exported=0;
        for(auto [priority,i]:ranking) {
            Tape donor;
            if(!compile(pool[i],donor)||donor.size()>best.size()+2)continue;
            std::cerr<<"ARCHIVE "<<donor.size();
            for(auto [op,a,b,dst]:donor)std::cerr<<' '<<op<<' '<<a<<' '<<b<<' '<<dst;
            std::cerr<<'\n';
            if(++exported==4)break;
        }
        return best;
    }
};
#include "main.inc"
