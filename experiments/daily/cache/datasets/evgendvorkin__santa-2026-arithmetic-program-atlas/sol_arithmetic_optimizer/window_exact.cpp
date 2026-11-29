// SOL: bounded exact window resynthesis with fixed physical-register boundary.
// Independently authored. Only commits reductions after full replay in Python.
#include <bits/stdc++.h>
using namespace std; using U=uint64_t; using W=__uint128_t;
struct Ins{char op;int a,b,d;}; struct P{string id;vector<U> starts,targets;U cap;int R;vector<Ins> prog;};
bool readp(P& p){string tag;int n,m,k;if(!(cin>>tag)||tag!="P")return false;cin>>p.id>>n;p.starts.resize(n);for(auto&v:p.starts)cin>>v;cin>>m;p.targets.resize(m);for(auto&v:p.targets)cin>>v;cin>>p.cap>>p.R>>k;p.prog.resize(k);for(auto &s:p.prog)cin>>s.op>>s.a>>s.b>>s.d;return true;}
U calc(char o,U a,U b,U cap){if(!a||!b)return 0;W v=0;if(o=='+')v=W(a)+b;else if(o=='*')v=W(a)*b;else if(o=='-'){if(a<=b)return 0;v=a-b;}else if(o=='/'){if(a%b)return 0;v=a/b;}return v&&v<=cap?U(v):0;}
// Find an operation computing z from current registers, optionally using a value index.
bool recipe(const vector<U>& a,U z,U cap,Ins& q){unordered_map<U,int> pos;for(int i=0;i<(int)a.size();i++)if(a[i])pos[a[i]]=i;auto tryop=[&](char o,int i,W b,bool rev){if(!b||b>cap)return false;auto it=pos.find(U(b));if(it==pos.end())return false;int j=it->second;if(calc(o,a[rev?j:i],a[rev?i:j],cap)!=z)return false;q={o,rev?j:i,rev?i:j,0};return true;};for(int i=0;i<(int)a.size();i++){U x=a[i];if(!x)continue;if(z>x&&tryop('+',i,z-x,false))return true;if(tryop('-',i,W(x)+z,true))return true;if(x>z&&tryop('-',i,x-z,false))return true;if(z%x==0&&tryop('*',i,z/x,false))return true;if(tryop('/',i,W(x)*z,true))return true;if(x%z==0&&tryop('/',i,x/z,false))return true;}return false;}
struct Req{U v;int d;};
int main(int argc,char**argv){double secs=2;int maxw=5;for(int i=1;i+1<argc;i+=2){string a=argv[i];if(a=="--time")secs=stod(argv[i+1]);if(a=="--max-window")maxw=stoi(argv[i+1]);}P p;while(readp(p)){auto begin=chrono::steady_clock::now();auto elapsed=[&](){return chrono::duration<double>(chrono::steady_clock::now()-begin).count();};int N=p.prog.size(),R=p.R;vector<vector<U>> snap(N+1,vector<U>(R));copy(p.starts.begin(),p.starts.end(),snap[0].begin());vector<U> vals(N);bool ok=true;for(int i=0;i<N;i++){auto q=p.prog[i];snap[i+1]=snap[i];vals[i]=calc(q.op,snap[i][q.a],snap[i][q.b],p.cap);if(!vals[i])ok=false;snap[i+1][q.d]=vals[i];}if(!ok)continue;
 vector<vector<char>> live(N+1,vector<char>(R));for(int i=N-1;i>=0;i--){live[i]=live[i+1];auto q=p.prog[i];live[i][q.d]=0;live[i][q.a]=live[i][q.b]=1;}
 unordered_set<U> tset(p.targets.begin(),p.targets.end()),initial(p.starts.begin(),p.starts.end());unordered_map<U,int> first,last;for(int i=0;i<N;i++)if(tset.count(vals[i])&&!initial.count(vals[i])){if(!first.count(vals[i]))first[vals[i]]=i;last[vals[i]]=i;}
 long long windows=0,eligible=0,checks=0;vector<Ins> best=p.prog;int bestl=-1,besth=-1;
 for(int l=0;l<N && elapsed()<secs;l++)for(int h=l+2;h<=N&&h<=l+maxw&&elapsed()<secs;h++){
   windows++;vector<Req> req;vector<char> protect(R);unordered_set<U> must;for(int d=0;d<R;d++)if(live[h][d]){if(snap[l][d]==snap[h][d])protect[d]=1;else {req.push_back({snap[h][d],d});must.insert(snap[h][d]);}}
   for(int i=l;i<h;i++){U v=vals[i];if(tset.count(v)&&!initial.count(v)&&first[v]>=l&&last[v]<h&&!must.count(v)){req.push_back({v,-1});must.insert(v);}}
   if(req.size()>2||req.size()>=size_t(h-l))continue;eligible++;
   auto goodend=[&](const vector<U>&r){for(int d=0;d<R;d++)if(live[h][d]&&r[d]!=snap[h][d])return false;return true;};
   auto accept=[&](const vector<Ins>& patch){if(N-(h-l)+(int)patch.size() >= (int)best.size())return;vector<Ins> tmp(p.prog.begin(),p.prog.begin()+l);tmp.insert(tmp.end(),patch.begin(),patch.end());tmp.insert(tmp.end(),p.prog.begin()+h,p.prog.end());vector<U>r(R);copy(p.starts.begin(),p.starts.end(),r.begin());unordered_set<U>seen(p.starts.begin(),p.starts.end());for(auto q:tmp){U v=calc(q.op,r[q.a],r[q.b],p.cap);if(!v)return;r[q.d]=v;seen.insert(v);}for(U v:p.targets)if(!seen.count(v))return;best=move(tmp);bestl=l;besth=h;};
   if(req.empty()){accept({});continue;}
   auto dests=[&](int d){vector<int>ds;if(d>=0)ds.push_back(d);else for(int k=0;k<R;k++)if(!protect[k])ds.push_back(k);return ds;};
   if(req.size()==1){Ins q;if(recipe(snap[l],req[0].v,p.cap,q))for(int d:dests(req[0].d)){auto r=snap[l];q.d=d;r[d]=req[0].v;if(goodend(r)){accept({q});break;}}}
   if(h-l<3||N-(h-l)+2>=(int)best.size())continue;
   auto try2=[&](U v,int d1,Req lastreq){Ins a;if(!recipe(snap[l],v,p.cap,a))return;for(int d:dests(d1)){if(elapsed()>=secs)return;auto r=snap[l];a.d=d;r[d]=v;Ins b;checks++;if(!recipe(r,lastreq.v,p.cap,b))continue;for(int e:dests(lastreq.d)){auto rr=r;b.d=e;rr[e]=lastreq.v;if(goodend(rr)){accept({a,b});return;}}}};
   if(req.size()==2){try2(req[0].v,req[0].d,req[1]);try2(req[1].v,req[1].d,req[0]);}
   else {U z=req[0].v;unordered_set<U> xs;auto add=[&](W x){if(x>0&&x<=p.cap)xs.insert(U(x));};for(U y:snap[l])if(y){if(z>y)add(z-y);add(W(z)+y);if(y>z)add(y-z);if(z%y==0)add(z/y);add(W(z)*y);if(y%z==0)add(y/z);}if(z%2==0)add(z/2);U rt=sqrtl((long double)z);while(W(rt)*rt<z)rt++;if(W(rt)*rt==z)add(rt);if(z==1){for(U y:snap[l])if(y)add(y);}for(U x:xs){if(elapsed()>=secs)break;try2(x,-1,req[0]);if(N-(h-l)+2>=(int)best.size())break;}}
 }
 cerr<<p.id<<" windows="<<windows<<" eligible="<<eligible<<" checks="<<checks<<" l="<<bestl<<" h="<<besth<<" seconds="<<elapsed()<<" -> "<<best.size()<<"\n";if(best.size()<p.prog.size()){cout<<"R "<<p.id<<' '<<N<<' '<<best.size()<<'\n';for(auto q:best)cout<<q.op<<' '<<q.a<<' '<<q.b<<' '<<q.d<<'\n';cout.flush();}
 }}
