// Serial reference implementation of the identical arithmetic kernel.
#define __device__
#define __global__
#define __forceinline__ inline
struct Index { int x, y; };
static thread_local Index blockIdx, threadIdx, blockDim{128,1};
static unsigned long long atomicCAS(unsigned long long* p,unsigned long long old,unsigned long long value){
    auto result=*p; if(result==old)*p=value; return result;
}
static unsigned atomicMin(unsigned* p,unsigned val){auto old=*p;if(val<old)*p=val;return old;}
static int atomicAdd(int* p,int val){auto old=*p;*p+=val;return old;}
#include "frontier_kernel.cu"
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
EXPORT void cpu_build(int gx,int gy,const U* first,int m,const U* base,const int* anchors,
                      int k,U limit,U* table,I* recipe,I mask){
    for(int i=0;i<m*k;++i){blockIdx.x=i/128;threadIdx.x=i%128;build(first,m,base,anchors,k,limit,table,recipe,mask);}
}
EXPORT void cpu_match(int gx,int gy,const U* terms,const int* costs,const int* offsets,
    const int* qr,const U* goals,const int* extra,const int* budget,const unsigned char* allowed,int n,
    const int* fa,const int* fb,const int* fc,int m,const int* anchors,int k,
    const U* table,const I* recipe,I mask,U limit,int cap,int* counts,int* hits,int start,int anchorstart,int allanchors){
    for(int q=0;q<gy;++q){
        blockIdx.y=q;
        int r=qr[q+start];
        for(int i=0;i<offsets[r+1]-offsets[r];++i){
            blockIdx.x=i/128;threadIdx.x=i%128;
            match(terms,costs,offsets,qr,goals,extra,budget,allowed,n,fa,fb,fc,m,anchors,k,table,recipe,mask,limit,cap,counts,hits,start,anchorstart,allanchors);
        }
    }
}
