// Each CUDA lane searches a complete program. A cycle invalidates the trial.
using W=unsigned;
using S=unsigned short;
const int WORDS=48;
const int STACK=256;
__device__ __forceinline__ W next(W& x){ x^=x<<13;x^=x>>17;x^=x<<5;return x; }
__device__ __forceinline__ bool has(const W* bits,int i){return (bits[i>>5]>>(i&31))&1u;}
__device__ __forceinline__ void put(W* bits,int i){bits[i>>5]|=1u<<(i&31);}
__device__ int evaluate(const W* edges,const int* off,const S* rules,int lane,int lanes,
        const int* roots,int nr,int first,int n,int stop,W* live){
    W path[WORDS];
    for(int w=0;w<(n+31)/32;++w){live[w]=0;path[w]=0;}
    for(int i=0;i<first;++i)put(live,i);
    int count=0,stack[STACK];
    for(int q=0;q<nr;++q){
        int sp=0;stack[sp++]=roots[q];
        while(sp){
            int v=stack[--sp];
            if(v<0){v=~v;put(live,v);path[v>>5]&=~(1u<<(v&31));continue;}
            if(has(live,v))continue;
            if(has(path,v)||sp>STACK-3||off[v]==off[v+1]||++count>stop)return 32767;
            put(path,v);
            W e=edges[off[v]+rules[v*lanes+lane]];
            int a=e&2047, b=(e>>11)&2047;
            stack[sp++]=~v;
            if(!has(live,b))stack[sp++]=b;
            if(a!=b && !has(live,a))stack[sp++]=a;
        }
    }
    return count;
}
extern "C" __global__ void walk(const W* edges,const int* off,const int* roots,int nr,
        int first,int n,const int* variants,int nv,int rounds,int incumbent,int lanes,
        int seed,S* current,S* winner,int* best,int* nvalid,
        const int* macros,const int* payload,int nmacro){
    int lane=blockIdx.x*blockDim.x+threadIdx.x;
    if(lane>=lanes||nv==0)return;
    W rng=(W(seed)^((lane+1)*0x9e3779b9u))|1u;
    W live[WORDS],scratch[WORDS];
    int record=incumbent;
    int score=evaluate(edges,off,current,lane,lanes,roots,nr,first,n,incumbent,live);
    int valid=0;
    for(int step=0;step<rounds;++step){
        int edit[32],old[32],used=0;
        int num=(next(rng)%100<72?1:2+(next(rng)%3));
        int trialnode=-1;
        if(nmacro && next(rng)%100<82){
            int m=next(rng)%nmacro;
            for(int rep=0;rep<2;++rep){
                const int* meta=macros+5*m;
                if(has(live,meta[0])){
                    for(int j=0;j<meta[2];++j){
                        int item=payload[meta[1]+j],v=item&4095,c=item>>12;
                        int at=v*lanes+lane;
                        if(current[at]==c)continue;
                        edit[used]=v;old[used++]=current[at];current[at]=c;
                    }
                }
                if(rep||next(rng)%3)break;
                if(meta[4]-meta[3]>1 && next(rng)%3!=0)m=meta[3]+next(rng)%(meta[4]-meta[3]);
                else m=next(rng)%nmacro;
            }
            if(used)num=0;
        }
        for(int move=0;move<num;++move){
            int v=trialnode;
            if(v<first||off[v+1]-off[v]<2){
                for(int s=0;s<18;++s){
                    v=variants[next(rng)%nv];
                    if(has(live,v))break;
                }
            }
            trialnode=-1;
            int cnt=off[v+1]-off[v];
            if(cnt<2)continue;
            int prev=current[v*lanes+lane];
            int c=(prev+1+next(rng)%(cnt-1))%cnt;
            edit[used]=v;old[used++]=prev;
            current[v*lanes+lane]=c;
            W edge=edges[off[v]+c];
            int a=edge&2047,b=(edge>>11)&2047;
            if(!has(live,a)&&next(rng)%2)trialnode=a;
            else if(!has(live,b)&&next(rng)%2)trialnode=b;
            // Repair a new two-node dependency cycle in the same proposal.
            for(int p=0;p<2;++p){
                int h=p?b:a;
                if(h<first||off[h+1]-off[h]<2||used>=7)continue;
                int at=h*lanes+lane, prior=current[at];
                W maker=edges[off[h]+prior];
                if((maker&2047)!=v&&((maker>>11)&2047)!=v)continue;
                int size=off[h+1]-off[h], shift=next(rng)%size;
                for(int j=0;j<size;++j){
                    int c2=(shift+j)%size; W alt=edges[off[h]+c2];
                    if((alt&2047)==v||((alt>>11)&2047)==v)continue;
                    edit[used]=h;old[used++]=prior;current[at]=c2;break;
                }
            }
            if(used>=6)break;
        }
        if(!used)continue;
        int proposed=evaluate(edges,off,current,lane,lanes,roots,nr,first,n,record+3,scratch);
        if(proposed<32767)++valid;
        bool keep=proposed<=score || (proposed<=record+1 && next(rng)%6==0)
                                  || (proposed<=record+2 && next(rng)%30==0);
        if(keep){
            score=proposed;
            for(int w=0;w<(n+31)/32;++w)live[w]=scratch[w];
            if(score<record){
                record=score;
                for(int v=first;v<n;++v)winner[v*lanes+lane]=current[v*lanes+lane];
            }
        }else while(used){--used;current[edit[used]*lanes+lane]=old[used];}
    }
    best[lane]=record;nvalid[lane]=valid;
}
