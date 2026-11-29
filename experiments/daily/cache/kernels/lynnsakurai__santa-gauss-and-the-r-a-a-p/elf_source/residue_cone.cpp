// Five-operation affine meet-in-the-middle search: t = a*b +/- r.
// a,b,r can each be an existing value or a one-operation expression.
// Modular buckets avoid factoring every synthesized remainder.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using U=uint64_t;using W=__uint128_t;
struct R{char op;int a,b;};
struct Query{int node,bound;std::vector<int> allowed;};
struct E{R step{};int leaf=-1;bool found=false;};
int main(){
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
    int n,q,width;U limit;
    while(std::cin>>n>>q>>limit>>width){
        std::vector<U> v(n);for(auto& x:v)std::cin>>x;
        std::vector<Query> queries(q);
        for(auto& query:queries){int count;std::cin>>query.node>>query.bound>>count;query.allowed.resize(count);for(auto& a:query.allowed)std::cin>>a;}
        std::unordered_map<U,std::vector<R>> bank;
        auto add=[&](W z,char op,int a,int b){if(!z||z>limit)return;auto& rs=bank[U(z)];if(rs.size()<64)rs.push_back({op,a,b});};
        for(int a=0;a<n;a++)for(int b=0;b<=a;b++){
            U x=v[a],y=v[b];add(W(x)+y,'+',a,b);add(W(x)*y,'*',a,b);
            if(x>y)add(x-y,'-',a,b);if(y>x)add(y-x,'-',b,a);
            if(x%y==0)add(x/y,'/',a,b);if(y%x==0)add(y/x,'/',b,a);
        }
        std::vector<U> keys=v;for(auto& x:bank)keys.push_back(x.first);
        std::sort(keys.begin(),keys.end());keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
        using Buckets=std::unordered_map<U,std::vector<U>>;
        std::unordered_map<U,Buckets> residues;
        auto buckets=[&](U a)->const Buckets&{
            auto found=residues.find(a);if(found!=residues.end())return found->second;
            std::unordered_set<U> wanted;
            for(auto& query:queries){U t=v[query.node]%a;wanted.insert(t);wanted.insert(t?a-t:0);}
            Buckets bs;for(U r:keys){U rem=r%a;if(wanted.count(rem))bs[rem].push_back(r);}
            return residues.emplace(a,std::move(bs)).first->second;
        };
        for(auto& query:queries){
            std::vector<bool> ok(n,false);std::unordered_map<U,int> leaves;
            for(int a:query.allowed){ok[a]=true;leaves.emplace(v[a],a);}
            auto find=[&](U x)->E{
                auto leaf=leaves.find(x);if(leaf!=leaves.end())return {{},leaf->second,true};
                auto it=bank.find(x);if(it!=bank.end())for(auto r:it->second)if(ok[r.a]&&ok[r.b])return {r,-1,true};
                return {};
            };
            std::vector<U> candidates;
            for(U a:keys){if(a<=1||W(a)*a>limit)continue;if(find(a).found)candidates.push_back(a);}
            std::vector<U> factors;
            if(width<=0||int(candidates.size())<=width)factors=candidates;
            else{
                int small=std::min(32,width/2);factors.insert(factors.end(),candidates.begin(),candidates.begin()+small);
                int left=width-small;
                for(int j=0;j<left;j++)factors.push_back(candidates[small+(candidates.size()-small)*j/left]);
            }
            U t=v[query.node];std::vector<std::vector<R>> answers;
            auto emit=[&](U a,U b,U r,char sign,bool reverse){
                E ea=find(a),eb=find(b),er=find(r);if(!ea.found||!eb.found||!er.found)return;
                std::vector<R> code;std::unordered_map<U,int> known=leaves;
                auto get=[&](U x,E e){
                    auto found=known.find(x);if(found!=known.end())return found->second;
                    int at=n+code.size();code.push_back(e.step);known[x]=at;return at;
                };
                int aa=get(a,ea),bb=get(b,eb),rr=get(r,er);U product=U(W(a)*b);
                int pp;
                auto found=known.find(product);
                if(found!=known.end())pp=found->second;
                else{pp=n+code.size();code.push_back({'*',aa,bb});known[product]=pp;}
                code.push_back(reverse?R{sign,rr,pp}:R{sign,pp,rr});
                if(int(code.size())>query.bound)return;
                if(!answers.empty()&&code.size()<answers.front().size())answers.clear();
                if(answers.empty()||code.size()==answers.front().size())if(answers.size()<16)answers.push_back(code);
            };
            for(U a:factors){
                const auto& bs=buckets(a);U rem=t%a;
                auto left=bs.find(rem);
                if(left!=bs.end())for(U r:left->second){
                    if(r<t){U b=(t-r)/a;if(b&&W(a)*b<=limit)emit(a,b,r,'+',false);}
                    else if(r>t){U b=(r-t)/a;if(b&&W(a)*b<=limit)emit(a,b,r,'-',true);}
                }
                auto right=bs.find(rem?a-rem:0);
                if(right!=bs.end())for(U r:right->second)if(W(t)+r<=limit){
                    U b=(t+r)/a;if(b)emit(a,b,r,'-',false);
                }
            }
            std::cout<<query.node<<' '<<answers.size()<<'\n';
            for(auto& code:answers){std::cout<<code.size();for(auto r:code)std::cout<<' '<<r.op<<' '<<r.a<<' '<<r.b;std::cout<<'\n';}
        }
        std::cout.flush();
    }
}
