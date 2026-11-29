// Bounded exact-integer affine-factor synthesis from a program-wide leaf pool.
// Factorization only proposes divisors: every operation is bounded and replayed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using U=uint64_t;using W=__uint128_t;
struct R{char op;int a,b;};
struct Inv{char op;bool rev;U x;};
U limit;std::mt19937_64 rng(20261124);
U mul(U a,U b,U m){return W(a)*b%m;}
U power(U a,U b,U m){U r=1;while(b){if(b&1)r=mul(r,a,m);a=mul(a,a,m);b>>=1;}return r;}
bool probable_prime(U n){
    if(n<2)return false;
    for(U p:{2,3,5,7,11,13,17,19,23,29,31,37}){if(n%p==0)return n==p;}
    U d=n-1;int s=0;while(!(d&1)){d>>=1;++s;}
    for(U a:{2ULL,325ULL,9375ULL,28178ULL,450775ULL,9780504ULL,1795265022ULL}){
        if(a%n==0)continue;U x=power(a%n,d,n);if(x==1||x==n-1)continue;
        bool ok=false;for(int j=1;j<s;j++){x=mul(x,x,n);if(x==n-1){ok=true;break;}}
        if(!ok)return false;
    }return true;
}
U gcd(U a,U b){while(b){U t=a%b;a=b;b=t;}return a;}
U rho(U n,int& budget){
    if(n%2==0)return 2;if(n%3==0)return 3;
    for(int attempt=0;attempt<5&&budget>0;attempt++){
        U y=2+rng()%(n-3),c=1+rng()%(n-1),r=1,g=1,x=0,ys=0;
        auto f=[&](U z){--budget;return U((W(z)*z+c)%n);};
        while(g==1&&budget>0){
            x=y;for(U i=0;i<r&&budget>0;i++)y=f(y);
            for(U k=0;k<r&&g==1&&budget>0;k+=64){
                ys=y;U q=1;
                for(U i=0;i<std::min(U(64),r-k)&&budget>0;i++){
                    y=f(y);U diff=x>y?x-y:y-x;q=mul(q,diff,n);
                }g=gcd(q,n);
            }r*=2;
        }
        if(g==n)while(budget>0){ys=f(ys);g=gcd(x>ys?x-ys:ys-x,n);if(g>1)break;}
        if(g>1&&g<n)return g;
    }return n;
}
void factor(U n,std::vector<U>& out,int& budget){
    if(n==1)return;
    if(probable_prime(n)||budget<=0){out.push_back(n);return;}
    U d=rho(n,budget);if(d==n){out.push_back(n);return;}
    factor(d,out,budget);factor(n/d,out,budget);
}
std::unordered_map<U,std::vector<U>> divisor_cache;
const std::vector<U>& divisors(U n){
    auto found=divisor_cache.find(n);if(found!=divisor_cache.end())return found->second;
    std::vector<U> f;int budget=80000;factor(n,f,budget);std::sort(f.begin(),f.end());
    std::vector<U> ds{1};
    for(size_t i=0;i<f.size();){size_t j=i;while(j<f.size()&&f[j]==f[i])++j;
        size_t old=ds.size();U power=1;
        for(size_t e=i;e<j;e++){power*=f[i];for(size_t k=0;k<old;k++)ds.push_back(ds[k]*power);}
        i=j;
    }
    std::sort(ds.begin(),ds.end());ds.erase(std::unique(ds.begin(),ds.end()),ds.end());
    return divisor_cache.emplace(n,std::move(ds)).first->second;
}
std::vector<Inv> inverse(U t,U a){
    std::vector<Inv> out;
    if(t>a)out.push_back({'+',false,t-a});
    if(a>t)out.push_back({'-',false,a-t});
    if(W(t)+a<=limit)out.push_back({'-',true,t+a});
    if(t%a==0)out.push_back({'*',false,t/a});
    if(a%t==0)out.push_back({'/',false,a/t});
    if(W(t)*a<=limit)out.push_back({'/',true,t*a});return out;
}
R combine(Inv i,int a,int b){return i.rev?R{i.op,b,a}:R{i.op,a,b};}
struct E{std::vector<R> code;int result=-1;};

int main(){
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
    int n,q,offset_width;
    while(std::cin>>n>>q>>limit>>offset_width){
        std::vector<U> values(n);for(auto& v:values)std::cin>>v;
        std::unordered_map<U,std::vector<R>> one;
        auto add=[&](W z,char op,int a,int b){
            if(!z||z>limit)return;auto& rs=one[U(z)];if(rs.size()<64)rs.push_back({op,a,b});
        };
        for(int a=0;a<n;a++)for(int b=0;b<=a;b++){
            U x=values[a],y=values[b];add(W(x)+y,'+',a,b);add(W(x)*y,'*',a,b);
            if(x>y)add(x-y,'-',a,b);if(y>x)add(y-x,'-',b,a);
            if(x%y==0)add(x/y,'/',a,b);if(y%x==0)add(y/x,'/',b,a);
        }
        divisor_cache.clear();
        for(int query=0;query<q;query++){
            int node,count,max_cost;std::cin>>node>>max_cost>>count;
            std::vector<int> allowed(count);std::vector<bool> ok(n,false);
            std::unordered_map<U,int> leaves;
            for(int& a:allowed){std::cin>>a;ok[a]=true;leaves.emplace(values[a],a);}
            std::unordered_map<U,E> cache;
            auto direct=[&](U z,E& e){
                auto leaf=leaves.find(z);if(leaf!=leaves.end()){e={{},leaf->second};return true;}
                auto f=one.find(z);if(f==one.end())return false;
                for(auto r:f->second)if(ok[r.a]&&ok[r.b]){e={{r},n};return true;}
                return false;
            };
            auto solve2=[&](U z)->E{
                auto cached=cache.find(z);if(cached!=cache.end())return cached->second;
                E answer;
                if(direct(z,answer)){cache[z]=answer;return answer;}
                for(int a:allowed)for(auto i:inverse(z,values[a])){
                    E inner;if(!direct(i.x,inner))continue;
                    auto code=inner.code;int h=inner.result;
                    code.push_back(combine(i,a,h));answer={code,n+int(code.size())-1};
                    cache[z]=answer;return answer;
                }
                if(z%2==0){E inner;if(direct(z/2,inner)){
                    auto code=inner.code;code.push_back({'+',inner.result,inner.result});
                    answer={code,n+int(code.size())-1};cache[z]=answer;return answer;}}
                U sq=std::sqrt((long double)z);while(W(sq)*sq>z)--sq;while(W(sq+1)*(sq+1)<=z)++sq;
                if(W(sq)*sq==z){E inner;if(direct(sq,inner)){
                    auto code=inner.code;code.push_back({'*',inner.result,inner.result});
                    answer={code,n+int(code.size())-1};cache[z]=answer;return answer;}}
                cache[z]=answer;return answer;
            };
            std::vector<std::vector<R>> answers;
            auto canonical=[&](const std::vector<R>& raw){
                std::vector<R> code;std::vector<U> vals=values;
                std::unordered_map<int,int> translate;std::unordered_map<U,int> known=leaves;
                for(size_t j=0;j<raw.size();j++){
                    auto r=raw[j];int a=r.a<n?r.a:translate.at(r.a),b=r.b<n?r.b:translate.at(r.b);
                    U x=vals[a],y=vals[b],z=0;
                    if(r.op=='+')z=x+y;else if(r.op=='-')z=x-y;else if(r.op=='*')z=x*y;else z=x/y;
                    auto found=known.find(z);
                    if(found!=known.end()&&j+1<raw.size())translate[n+j]=found->second;
                    else{int idx=n+code.size();code.push_back({r.op,a,b});vals.push_back(z);known[z]=idx;translate[n+j]=idx;}
                }return code;
            };
            auto attempt=[&](U product,int leaf,Inv tail){
                if(!product||product>limit)return;
                const auto& ds=divisors(product);
                int scanned=0;
                for(U d:ds){
                    if(d<=1||d>product/d)continue;
                    U co=product/d;E a=solve2(d);if(a.result<0)continue;
                    E b=solve2(co);if(b.result<0)continue;
                    int cost=a.code.size()+(d==co?0:b.code.size())+1+(leaf>=0);
                    if(cost>max_cost+2)continue;
                    std::vector<R> code=a.code;int shift=code.size();
                    if(d!=co)for(auto r:b.code){if(r.a>=n)r.a+=shift;if(r.b>=n)r.b+=shift;code.push_back(r);}
                    int br=d==co?a.result:(b.result>=n?b.result+shift:b.result);
                    int prod=n+code.size();code.push_back({'*',a.result,br});
                    if(leaf>=0)code.push_back(combine(tail,leaf,prod));
                    code=canonical(code);
                    if(!code.empty()&&int(code.size())<=max_cost)answers.push_back(code);
                    if(answers.size()>=16||++scanned>=128)break;
                }
            };
            U target=values[node];attempt(target,-1,{'+',false,0});
            int width=offset_width<=0?count:std::min(count,offset_width);
            for(int j=0;j<width&&answers.size()<16;j++){
                int a=allowed[j];
                for(auto t:inverse(target,values[a])){
                    // +/- remainders, exact quotient/multiple relations are all legal.
                    attempt(t.x,a,t);if(answers.size()>=16)break;
                }
            }
            std::cout<<node<<' '<<answers.size()<<'\n';
            for(auto& code:answers){std::cout<<code.size();for(auto r:code)std::cout<<' '<<r.op<<' '<<r.a<<' '<<r.b;std::cout<<'\n';}
        }
        std::cout.flush();
    }
}
