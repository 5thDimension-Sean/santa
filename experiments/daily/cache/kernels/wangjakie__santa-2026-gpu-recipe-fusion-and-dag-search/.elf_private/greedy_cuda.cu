// Parallel deletion orders. Each individual test computes unrestricted arithmetic closure.
using Word=unsigned;
const int MW=48;
__device__ __forceinline__ bool on(const Word* s,int v){return (s[v>>5]>>(v&31))&1u;}
__device__ __forceinline__ void add(Word* s,int v){s[v>>5]|=1u<<(v&31);}
__device__ __forceinline__ void drop(Word* s,int v){s[v>>5]&=~(1u<<(v&31));}
__device__ __forceinline__ Word rng32(Word& x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
__device__ bool covers(const Word* edges,const int* off,const Word* allowed,
                       const int* roots,int nr,int first,int n){
    Word seen[MW];for(int w=0;w<(n+31)/32;++w)seen[w]=0;
    for(int v=0;v<first;++v)add(seen,v);
    bool progress=true;
    while(progress){
        progress=false;
        for(int v=first;v<n;++v){
            if(!on(allowed,v)||on(seen,v))continue;
            for(int j=off[v];j<off[v+1];++j){
                Word edge=edges[j];
                if(on(seen,edge&2047)&&on(seen,(edge>>11)&2047)){
                    add(seen,v);progress=true;break;
                }
            }
        }
        bool ok=true;for(int k=0;k<nr;++k)if(!on(seen,roots[k])){ok=false;break;}
        if(ok)return true;
    }
    return false;
}
extern "C" __global__ void greedy(const Word* edges,const int* off,const int* roots,int nr,
        int first,int n,int original,const int* permutations,const int* eligible,int m,
        int lanes,int seed,int initial_size,int* scores,Word* result){
    int lane=blockIdx.x*blockDim.x+threadIdx.x;if(lane>=lanes)return;
    Word r=(Word(seed)^((lane+1)*0x9e3779b9u))|1u;
    Word allowed[MW];int words=(n+31)/32;
    for(int w=0;w<words;++w)allowed[w]=0;
    for(int v=0;v<original;++v)add(allowed,v);
    int count=original-first;
    int threshold=8+(lane%7)*13;
    for(int v=original;v<n;++v)if(int(rng32(r)%100)<threshold){add(allowed,v);++count;}
    for(int j=0;j<m;++j){
        int v=eligible[permutations[j*lanes+lane]];
        if(!on(allowed,v))continue;
        drop(allowed,v);
        if(covers(edges,off,allowed,roots,nr,first,n))--count;else add(allowed,v);
    }
    scores[lane]=count;
    if(count<initial_size)for(int w=0;w<words;++w)result[w*lanes+lane]=allowed[w];
}
