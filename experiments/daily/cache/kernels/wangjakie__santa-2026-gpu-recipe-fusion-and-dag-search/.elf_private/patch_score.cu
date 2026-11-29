// Exact dependency-union size for several sparse rewrites, one trial per CUDA lane.
using U=unsigned;
const int ME=32;
__device__ __forceinline__ int local_index(int v,int n,const int* keys,int count){
    if(v<n)return v;
    for(int j=count-1;j>=0;--j)if(keys[j]==v)return n+j;
    return -1;
}
extern "C" __global__ void patch_score(const int* ba,const int* bb,int first,int n,
      const int* roots,int nr,const int* edits,const int* offsets,const int* combos,
      int jobs,int* results){
    int lane=blockIdx.x*blockDim.x+threadIdx.x;if(lane>=jobs)return;
    int keys[ME],pa[ME],pb[ME],count=0;
    for(int i=0;i<4;++i){
        int p=combos[lane*4+i];if(p<0)break;
        for(int j=offsets[p];j<offsets[p+1];++j){
            int v=edits[3*j],at=0;
            while(at<count&&keys[at]!=v)++at;
            if(at==count){if(count==ME){results[lane]=32767;return;}keys[count++]=v;}
            pa[at]=edits[3*j+1];pb[at]=edits[3*j+2];
        }
    }
    for(int j=0;j<count;++j){
        pa[j]=local_index(pa[j],n,keys,count);pb[j]=local_index(pb[j],n,keys,count);
        if(pa[j]<0||pb[j]<0){results[lane]=32767;return;}
    }
    U done[32],path[32];int size=(n+count+31)/32;
    if(size>32){results[lane]=32767;return;}
    for(int j=0;j<size;++j){done[j]=0;path[j]=0;}
    int stack[256],score=0;
    for(int q=0;q<nr;++q){
        int top=0;stack[top++]=roots[q];
        while(top){
            int v=stack[--top];
            if(v<0){v=~v;U bit=1u<<(v&31);done[v>>5]|=bit;path[v>>5]&=~bit;continue;}
            U bit=1u<<(v&31);
            if(v<first||(done[v>>5]&bit))continue;
            if((path[v>>5]&bit)||top>252){results[lane]=32767;return;}
            path[v>>5]|=bit;++score;
            int j=v>=n?v-n:count-1;
            if(v<n)while(j>=0&&keys[j]!=v)--j;
            int a=j>=0?pa[j]:ba[v],b=j>=0?pb[j]:bb[v];
            stack[top++]=~v;stack[top++]=a;if(b!=a)stack[top++]=b;
        }
    }
    results[lane]=score;
}
