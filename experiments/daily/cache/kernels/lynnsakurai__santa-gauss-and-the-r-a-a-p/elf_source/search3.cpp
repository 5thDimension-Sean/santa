// Exact bounded three-operation DAG synthesis from a program-wide value pool.
// All generated expressions are independently replayed by the Python validator.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>
using U = uint64_t;
using W = __uint128_t;
struct R { char op; int a, b; };
struct I { char op; bool rev; U value; };
using Bank = std::unordered_map<U, std::vector<R>>;
std::vector<I> inverse(U t, U a, U limit) {
    std::vector<I> z;
    if (t>a) z.push_back({'+',false,t-a});
    if (a>t) z.push_back({'-',false,a-t});
    if (W(t)+a<=limit) z.push_back({'-',true,t+a});
    if (t%a==0) z.push_back({'*',false,t/a});
    if (a%t==0) z.push_back({'/',false,a/t});
    if (W(t)*a<=limit) z.push_back({'/',true,t*a});
    return z;
}
R combine(I i, int a, int b) { return i.rev ? R{i.op,b,a}:R{i.op,a,b}; }
int main() {
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    int n, q; U limit;
    while (std::cin>>n>>q>>limit) {
        std::vector<U> v(n);
        for (auto &x:v) std::cin>>x;
        Bank bank;
        auto add = [&](W z, char op, int a, int b) {
            if (z==0 || z>limit) return;
            auto &rs = bank[U(z)];
            if (rs.size()<12) rs.push_back({op,a,b});
        };
        for (int a=0;a<n;a++) for (int b=0;b<=a;b++) {
            U x=v[a], y=v[b];
            add(W(x)+y,'+',a,b); add(W(x)*y,'*',a,b);
            if (x>y) add(x-y,'-',a,b);
            if (y>x) add(y-x,'-',b,a);
            if (x%y==0) add(x/y,'/',a,b);
            if (y%x==0) add(y/x,'/',b,a);
        }
        // Sorted keys make search deterministic across STL implementations.
        std::vector<U> keys;
        for (auto &kv:bank) keys.push_back(kv.first);
        std::sort(keys.begin(),keys.end());
        for (int query=0;query<q;query++) {
            int node, count; std::cin>>node>>count;
            std::vector<int> allowed(count); std::vector<bool> ok(n,false);
            for (int &a:allowed) { std::cin>>a; ok[a]=true; }
            std::unordered_map<U,int> leaves;
            for (int a:allowed) leaves.emplace(v[a],a);
            std::vector<std::vector<R>> answers;
            auto valid = [&](R r) {return ok[r.a]&&ok[r.b];};
            auto find = [&](U z, R &out) {
                auto it=bank.find(z); if(it==bank.end()) return false;
                for (auto r:it->second) if(valid(r)) {out=r; return true;}
                return false;
            };
            auto two = [&](U t, std::vector<R> &out) {
                for (int a:allowed) for (auto i:inverse(t,v[a],limit)) {
                    R r;
                    if (find(i.value,r)) {out={r,combine(i,a,n)}; return true;}
                }
                R r;
                if (t%2==0 && find(t/2,r)) {out={r,{'+',n,n}};return true;}
                U s=std::sqrt((long double)t);
                while(W(s)*s>t) --s;
                while(W(s+1)*(s+1)<=t) ++s;
                if (W(s)*s==t && find(s,r)) {out={r,{'*',n,n}};return true;}
                return false;
            };
            U t=v[node];
            // A chain of three operations, allowing repeated intermediate use.
            for (int a:allowed) {
                for (auto i:inverse(t,v[a],limit)) {
                    std::vector<R> rs;
                    if (two(i.value,rs)) {
                        rs.push_back(combine(i,a,n+1)); answers.push_back(rs);
                    }
                }
                if(answers.size()>=8) break;
            }
            // Two independent one-operation values followed by a merge.
            if (answers.size()<8) for (U x:keys) {
                R rx;
                if(!find(x,rx)) continue;
                for(auto i:inverse(t,x,limit)) {
                    R ry;
                    if(find(i.value,ry)) answers.push_back({rx,ry,combine(i,n,n+1)});
                }
                if(answers.size()>=8) break;
            }
            // Reuse a freshly built value in the second and third instructions.
            if(answers.size()<8) for(U x:keys) {
                R rx; if(!find(x,rx)) continue;
                for(auto i:inverse(t,x,limit)) {
                    U y=i.value;
                    for(auto j:inverse(y,x,limit)) {
                        auto it=leaves.find(j.value);
                        if(it!=leaves.end())
                            answers.push_back({rx,combine(j,n,it->second),combine(i,n,n+1)});
                    }
                    if (W(x)*x==y) answers.push_back({rx,{'*',n,n},combine(i,n,n+1)});
                    if (W(x)+x==y) answers.push_back({rx,{'+',n,n},combine(i,n,n+1)});
                }
                if(answers.size()>=8) break;
            }
            // Final self-operation (e.g. squaring a two-operation value).
            std::vector<R> rs;
            if(t%2==0 && two(t/2,rs)) {rs.push_back({'+',n+1,n+1});answers.push_back(rs);}
            U s=std::sqrt((long double)t);
            while(W(s)*s>t) --s;
            while(W(s+1)*(s+1)<=t) ++s;
            if(W(s)*s==t && two(s,rs)) {rs.push_back({'*',n+1,n+1});answers.push_back(rs);}
#ifdef SEARCH_FOUR
            // A new four-operation family: one locally relevant expression
            // combines with a global two-operation expression. The one-op
            // branch is chosen from the first 16 boundary/nearby leaves.
            // Bound the proposal count; this is not exhaustive synthesis.
            if(answers.empty()) {
                std::vector<U> local_keys;
                int width=std::min(16,count);
                auto local_add=[&](W x) {
                    if(x>0 && x<=limit) local_keys.push_back(U(x));
                };
                for(int ia=0;ia<width;ia++) for(int ib=0;ib<=ia;ib++) {
                    U x=v[allowed[ia]],y=v[allowed[ib]];
                    local_add(W(x)+y);local_add(W(x)*y);
                    if(x>y)local_add(x-y);if(y>x)local_add(y-x);
                    if(x%y==0)local_add(x/y);if(y%x==0)local_add(y/x);
                }
                std::sort(local_keys.begin(),local_keys.end());
                local_keys.erase(std::unique(local_keys.begin(),local_keys.end()),local_keys.end());
                for(U x:local_keys) {
                    if(leaves.count(x))continue;
                    R rx;if(!find(x,rx))continue;
                    for(auto outer:inverse(t,x,limit)) {
                        std::vector<R> ys;
                        if(two(outer.value,ys)) {
                            for(auto &r:ys) {
                                if(r.a>=n)++r.a;
                                if(r.b>=n)++r.b;
                            }
                            answers.push_back({rx,ys[0],ys[1],combine(outer,n,n+2)});
                        }
                    }
                    if(answers.size()>=8)break;
                }
            }
            // A bounded four-operation family: two catalogue expressions form
            // a product, then one existing value is added/subtracted/etc.
            // Small factors are prioritized; 256 spread-out large factors add
            // diversity without an unbounded quadratic catalogue search.
            if(answers.empty()) {
                std::vector<U> factors;
#ifdef FULL_FACTOR_DICTIONARY
                for(U x:keys) if(x>1) factors.push_back(x);
#else
                for(U x:keys) if(x>1 && x<=100000) factors.push_back(x);
                size_t stride=std::max(size_t(1),keys.size()/256);
                for(size_t j=0;j<keys.size();j+=stride)
                    if(keys[j]>100000) factors.push_back(keys[j]);
#endif
                for(int a:allowed) {
                    for(auto outer:inverse(t,v[a],limit)) {
                        U w=outer.value;
                        for(U x:factors) {
                            if(x>w/x) break; // the other factor covers the symmetric case
                            if(w%x) continue;
                            R rx,ry;
                            if(find(x,rx) && find(w/x,ry))
                                answers.push_back({rx,ry,{'*',n,n+1},combine(outer,a,n+2)});
                            if(answers.size()>=8) break;
                        }
                        if(answers.size()>=8) break;
                    }
                    if(answers.size()>=8) break;
                }
            }
#endif
            std::cout<<node<<' '<<answers.size()<<'\n';
            for(auto &answer:answers) {
                for(auto r:answer) std::cout<<r.op<<' '<<r.a<<' '<<r.b<<' ';
                std::cout<<'\n';
            }
        }
        std::cout.flush();
    }
}
