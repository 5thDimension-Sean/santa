// Exact shifted-target GCD proposals. This is discovery, not a significance test.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <vector>
using U=uint64_t;
int main(){
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
    int n,E;U floor;
    while(std::cin>>n>>E>>floor){
        std::vector<U> T(n);for(auto& t:T)std::cin>>t;
        std::map<U,std::map<int,int>> links;
        for(int i=0;i<n;i++)for(int j=0;j<i;j++){
            for(int a=-E;a<=E;a++){
                if(a>0&&T[i]<=U(a))continue;
                U x=a>=0?T[i]-a:T[i]+(-a);
                for(int b=-E;b<=E;b++){
                    if(b>0&&T[j]<=U(b))continue;
                    U y=b>=0?T[j]-b:T[j]+(-b);
                    U g=std::gcd(x,y);if(g<floor)continue;
                    auto& ls=links[g];
                    if(!ls.count(i)||std::abs(a)<std::abs(ls[i]))ls[i]=a;
                    if(!ls.count(j)||std::abs(b)<std::abs(ls[j]))ls[j]=b;
                }
            }
        }
        std::vector<std::pair<U,std::map<int,int>>> out;
        for(auto& x:links)out.push_back(x);
        std::sort(out.begin(),out.end(),[](auto& a,auto& b){
            if(a.second.size()!=b.second.size())return a.second.size()>b.second.size();return a.first>b.first;
        });
        std::cout<<out.size()<<'\n';
        for(auto& [g,ls]:out){std::cout<<g<<' '<<ls.size();for(auto& [i,e]:ls)std::cout<<' '<<i<<' '<<e;std::cout<<'\n';}
        std::cout.flush();
    }
}
