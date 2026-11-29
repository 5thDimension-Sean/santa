// PyTorch owns all device buffers. NVRTC compiles the bounded integer operations.
using U = unsigned long long;
using I = unsigned;
#ifndef ELF_WITNESSES
#define ELF_WITNESSES 1
#endif
const I EMPTY = 0xffffffffu;
__device__ __forceinline__ I bucket(U x,I mask){
    x ^= x>>30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x>>27; x *= 0x94d049bb133111ebULL;
    return I(x^(x>>31)) & mask;
}
__device__ __forceinline__ U eval(int op,U a,U b,U limit){
    if(op==0)return a<=limit-b?a+b:0;
    if(op==1)return a>b?a-b:0;
    if(op==2)return b>a?b-a:0;
    if(op==3)return a<=limit/b?a*b:0;
    if(op==4)return a%b==0?a/b:0;
    return b%a==0?b/a:0;
}
__device__ __forceinline__ void insert(U x,I code,U* table,I* recipe,I mask){
    I pos=bucket(x,mask);
    while(true){
        U earlier=atomicCAS(table+pos,0ULL,x);
        if(!earlier || earlier==x){
            for(int i=0;i<ELF_WITNESSES;++i){
                I old=atomicMin(recipe+pos*ELF_WITNESSES+i,code);
                if(old==EMPTY || old==code)break;
                if(old>code)code=old;
            }
            return;
        }
        pos=(pos+1)&mask;
    }
}
extern "C" __global__ void build(const U* first,int m,const U* base,const int* anchors,
                                 int k,U limit,U* table,I* recipe,I mask){
    int job=blockIdx.x*blockDim.x+threadIdx.x;
    if(job<m)insert(first[job],job,table,recipe,mask);
    if(job>=m*k)return;
    int i=job/k,j=job%k;
    U a=first[i],b=base[anchors[j]];
    #pragma unroll
    for(int op=0;op<6;++op){
        U x=eval(op,a,b,limit);
        if(x&&x!=a&&x!=b)insert(x,m+6*job+op,table,recipe,mask);
    }
}
__device__ __forceinline__ I bucket_for_value(U x,const U* table,I mask){
    I pos=bucket(x,mask);
    for(;;){U y=table[pos];if(y==x)return pos;if(!y)return EMPTY;pos=(pos+1)&mask;}
}
__device__ __forceinline__ I lookup(U x,const U* table,const I* recipe,I mask){
    I pos=bucket_for_value(x,table,mask);
    return pos==EMPTY?EMPTY:recipe[pos*ELF_WITNESSES];
}
extern "C" __global__ void match(
    const U* terms,const int* costs,const int* offsets,const int* qroot,const U* goals,
    const int* extra,const int* budget,const unsigned char* allowed,int n,
    const int* fa,const int* fb,const int* fc,int m,const int* anchors,int k,
    const U* table,const I* recipe,I mask,U limit,int cap,int* counts,int* hits,int qstart,
    int anchorstart,int allanchors){
    int query=blockIdx.y+qstart,root=qroot[query];
    int left=offsets[root]+blockIdx.x*blockDim.x+threadIdx.x;
    if(left>=offsets[root+1])return;
    int leftcost=costs[left]+1+extra[query];
    if(leftcost>=budget[root])return;
    U x=terms[left],t=goals[query];
    if(x==t)return;
    U y[6]={t>x?t-x:0,x>t?x-t:0,t<=limit-x?t+x:0,
            t%x==0?t/x:0,x%t==0?x/t:0,t<=limit/x?t*x:0};
    for(int op=0;op<6;++op){
        if(!y[op]||y[op]==t)continue;
        I pos=bucket_for_value(y[op],table,mask);
        if(pos==EMPTY)continue;
        for(int witness=0;witness<ELF_WITNESSES;++witness){
        I descriptor=recipe[pos*ELF_WITNESSES+witness];
        if(descriptor==EMPTY)break;
        if(anchorstart && descriptor<I(m))continue;
        int idx=descriptor,stage=0;
        if(descriptor>=I(m)){
            I pair=(descriptor-m)/6;
            if(!allowed[root*n+anchors[pair%k]])continue;
            idx=pair/k;stage=1;
        }
        if(!allowed[root*n+fa[idx]]||!allowed[root*n+fb[idx]])continue;
        int cost=leftcost+stage+fc[idx];
        if(cost>=budget[root])continue;
        // Separate quotas per proposed length keep intrinsically shorter matches.
        int group=root*9+cost;
        int slot=atomicAdd(counts+group,1);
        if(slot<cap){
            int at=(group*cap+slot)*4;
            I global=descriptor;
            if(stage){I pair=(descriptor-m)/6;global=m+6*(idx*allanchors+anchorstart+pair%k)+(descriptor-m)%6;}
            hits[at]=query;hits[at+1]=left;hits[at+2]=global;hits[at+3]=op;
        }
        break;
        }
    }
}
