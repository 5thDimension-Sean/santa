// SOL register-tape repair: delete a value, rederive suffix on physical registers.
// Independently authored; no graph-to-register compilation is needed.
#include <bits/stdc++.h>
using namespace std; using U=uint64_t; using W=__uint128_t;
struct Ins{char op;int a,b,d;};
struct Step{Ins ins;U x,y,v;};
struct P{string id;vector<U> starts,targets;U cap;int R;vector<Ins> prog;};
bool readp(P& p){string tag;int n,m,k;if(!(cin>>tag)||tag!="P")return false;cin>>p.id>>n;p.starts.resize(n);for(auto&v:p.starts)cin>>v;cin>>m;p.targets.resize(m);for(auto&v:p.targets)cin>>v;cin>>p.cap>>p.R>>k;p.prog.resize(k);for(auto &s:p.prog)cin>>s.op>>s.a>>s.b>>s.d;return true;}
U calc(char op,U a,U b,U cap){if(!a||!b)return 0;W v=0;if(op=='+')v=W(a)+b;else if(op=='*')v=W(a)*b;else if(op=='-'){if(a<=b)return 0;v=a-b;}else if(op=='/'){if(a%b)return 0;v=a/b;}return v&&v<=cap?U(v):0;}
using Clock=chrono::steady_clock;
int main(int argc,char**argv){double secs=1;uint64_t seed=1;for(int i=1;i+1<argc;i+=2){string a=argv[i];if(a=="--time")secs=stod(argv[i+1]);if(a=="--seed")seed=stoull(argv[i+1]);}mt19937_64 rng(seed);P p;while(readp(p)){
 auto t0=Clock::now();auto elapsed=[&](){return chrono::duration<double>(Clock::now()-t0).count();};int N=p.prog.size();vector<Step>s;vector<vector<U>>snap;vector<U>r(p.R);copy(p.starts.begin(),p.starts.end(),r.begin());snap.push_back(r);unordered_map<U,vector<int>>uses;unordered_map<U,int>occ;unordered_set<U>targets(p.targets.begin(),p.targets.end());for(U v:p.starts)occ[v]++;
 bool good=true;for(int i=0;i<N;i++){auto q=p.prog[i];U x=r[q.a],y=r[q.b],v=calc(q.op,x,y,p.cap);if(!v){good=false;break;}s.push_back({q,x,y,v});uses[x].push_back(i);if(x!=y)uses[y].push_back(i);occ[v]++;r[q.d]=v;snap.push_back(r);}if(!good)continue;
 vector<int>cuts;for(int i=0;i<N;i++)if(!targets.count(s[i].v)||occ[s[i].v]>1)cuts.push_back(i);shuffle(cuts.begin(),cuts.end(),rng);stable_sort(cuts.begin(),cuts.end(),[&](int a,int b){return (occ[s[a].v]>1)>(occ[s[b].v]>1);});
 auto nextuse=[&](U v,int i){auto f=uses.find(v);if(f==uses.end())return N+1;auto it=upper_bound(f->second.begin(),f->second.end(),i);return it==f->second.end()?N+1:*it;};
 long long attempts=0,missing=0,repairs=0;vector<Ins>best=p.prog;int bestcut=-1;
 for(int mode=0;mode<5&&elapsed()<secs;mode++)for(int cut:cuts){if(elapsed()>=secs)break;attempts++;r=snap[cut];vector<Ins>out(p.prog.begin(),p.prog.begin()+cut);vector<char>done(N);for(int i=0;i<=cut;i++)done[i]=1;int remaining=N-cut-1;bool ok=true;int frontier=cut+1;
  auto locate=[&](U v,int pref){if(r[pref]==v)return pref;for(int j=0;j<p.R;j++)if(r[j]==v)return j;return -1;};
  auto recipe=[&](int i,Ins& q){auto z=s[i];int a=locate(z.x,z.ins.a),b=locate(z.y,z.ins.b);if(a>=0&&b>=0){q={z.ins.op,a,b,z.ins.d};return true;}for(int j=0;j<p.R;j++)if(r[j])for(int k=0;k<p.R;k++)if(r[k]){for(char op: {'+','-','*','/'}){if((op=='+'||op=='*')&&k<j)continue;if(calc(op,r[j],r[k],p.cap)==z.v){q={op,j,k,z.ins.d};return true;}}}return false;};
  while(remaining){while(frontier<N&&done[frontier])frontier++;if(frontier==N){ok=false;break;}int chosen=-1;Ins q{};int look=mode==4?12:mode==3?5:0;for(int i=frontier;i<N&&i<=frontier+look;i++){if(done[i])continue; if(locate(s[i].v,s[i].ins.d)>=0){chosen=i;q.op=0;break;}if(recipe(i,q)){chosen=i;break;}}if(chosen<0){missing++;ok=false;break;}int i=chosen;done[i]=1;remaining--;if(!q.op)continue;
   if(mode==1||mode==2||mode>=3){int d=q.d;int rank=nextuse(r[d],frontier);if(!r[d])rank=N+2;for(int j=0;j<p.R;j++){int u=!r[j]?N+2:nextuse(r[j],frontier); // preserve values with immediate future consumers
     if(u>rank||(mode==2&&u==rank&&rng()%4==0)){rank=u;d=j;}}if(mode!=1||rank>frontier+1)q.d=d;}
   if(q.op!=s[i].ins.op||q.a!=s[i].ins.a||q.b!=s[i].ins.b||q.d!=s[i].ins.d)repairs++;
   r[q.d]=s[i].v;out.push_back(q);if((int)out.size()>=(int)best.size()){ok=false;break;}
  }
  if(ok&&out.size()<best.size()){vector<U> rr(p.R);copy(p.starts.begin(),p.starts.end(),rr.begin());unordered_set<U>seen(p.starts.begin(),p.starts.end());for(auto q:out){U v=calc(q.op,rr[q.a],rr[q.b],p.cap);if(!v){ok=false;break;}rr[q.d]=v;seen.insert(v);}for(U v:p.targets)if(!seen.count(v))ok=false;if(ok){best=move(out);bestcut=cut;}}
 }
 cerr<<p.id<<" attempts="<<attempts<<" missing="<<missing<<" repairs="<<repairs<<" cut="<<bestcut<<" seconds="<<elapsed()<<" -> "<<best.size()<<"\n";if(best.size()<p.prog.size()){cout<<"R "<<p.id<<' '<<p.prog.size()<<' '<<best.size()<<'\n';for(auto q:best)cout<<q.op<<' '<<q.a<<' '<<q.b<<' '<<q.d<<'\n';cout.flush();}
}}
