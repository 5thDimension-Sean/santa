// Enumerate reusable arithmetic intermediates and exact binary rules.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>
using V=long long;
struct Key { int witnesses=0; };
template<class F> void walk(V a,V b,V limit,F emit){
    if(a<=limit-b)emit(a+b,0);
    if(a!=b)emit(a>b?a-b:b-a,a>b?1:2);
    if(a<=limit/b)emit(a*b,3);
    if(a%b==0)emit(a/b,4);
    if(a!=b && b%a==0)emit(b/a,5);
}
int main(){
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
    int n,budget,seed; V limit;
    while(std::cin>>n>>budget>>seed>>limit){
        bool factor_mode=budget<0;
        budget=std::abs(budget);
        std::mt19937 rng(seed);
        std::vector<V> values(n);
        std::unordered_map<V,int> ids;
        for(int i=0;i<n;i++){std::cin>>values[i];ids[values[i]]=i;}
        std::unordered_map<V,Key> mid;
        for(int i=0;i<n;i++)for(int j=0;j<=i;j++){
            auto a=values[i],b=values[j];
            walk(a,b,limit,[&](V x,int op){if(x!=a && x!=b && !ids.count(x))++mid[x].witnesses;});
        }
        std::vector<std::pair<uint64_t,V>> ranked;
        for(auto& [x,w]:mid)if(w.witnesses>=2)
            ranked.push_back({(uint64_t(std::min(6,w.witnesses))<<32)|rng(),x});
        std::sort(ranked.rbegin(),ranked.rend());
        if(factor_mode){
            std::unordered_map<V,int> weight;
            for(int i=0;i<n;++i)for(int j=0;j<i;++j){
                V a=values[i],b=values[j],d=std::gcd(a,b);
                if(d<=2||d==a||d==b)continue;
                V x=a/d,y=b/d;
                int present=int(ids.count(d))+int(ids.count(x))+int(ids.count(y));
                int near=int(mid.count(d))+int(mid.count(x))+int(mid.count(y));
                if(present+near<2)continue;
                for(V h:{d,x,y})if(!ids.count(h))weight[h]+=1+4*present+near;
            }
            std::vector<std::pair<uint64_t,V>> alternatives;
            for(auto [h,weight_]:weight)
                alternatives.push_back({(uint64_t(weight_)<<32)|rng(),h});
            std::sort(alternatives.rbegin(),alternatives.rend());
            for(int i=0;i<std::min<int>(budget,alternatives.size());++i){
                auto h=alternatives[i].second;ids[h]=int(values.size());values.push_back(h);
            }
        }
        for(int i=0;i<std::min<int>(budget,ranked.size());++i){
            auto x=ranked[i].second;if(!ids.count(x)){ids[x]=int(values.size());values.push_back(x);}
        }
        std::cout<<values.size();for(auto x:values)std::cout<<' '<<x;std::cout<<'\n';
        for(int i=0;i<int(values.size());i++)for(int j=0;j<=i;j++){
            auto a=values[i],b=values[j];
            walk(a,b,limit,[&](V x,int op){auto it=ids.find(x);
                if(x!=a && x!=b && it!=ids.end())std::cout<<it->second<<' '<<i<<' '<<j<<' '<<op<<'\n';
            });
        }
        std::cout<<"-1\n"<<std::flush;
    }
}
