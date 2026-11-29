// Single-thread reference used to check CUDA scores on identical sparse rewrites.
#define __global__
#define __device__
#define __forceinline__ inline
struct Index{int x;};
static thread_local Index blockIdx,threadIdx,blockDim{128};
#include "patch_score.cu"
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
EXPORT void reference_score(const int* ba,const int* bb,int first,int n,const int* roots,int nr,
    const int* edits,const int* offsets,const int* combos,int jobs,int* results){
    for(int i=0;i<jobs;++i){
        blockIdx.x=i/128;threadIdx.x=i%128;
        patch_score(ba,bb,first,n,roots,nr,edits,offsets,combos,jobs,results);
    }
}
