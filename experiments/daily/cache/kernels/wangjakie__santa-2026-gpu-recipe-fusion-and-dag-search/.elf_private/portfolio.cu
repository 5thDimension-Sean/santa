// Mix complete target proofs from independently verified parents.
using U=unsigned;
__device__ __forceinline__ U random_word(U& x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
extern "C" __global__ void portfolio(const U* masks,int nr,int np,int nw,int lanes,int moves,int seed,
                                    int* scores,unsigned char* winners){
    int lane=blockIdx.x*blockDim.x+threadIdx.x;if(lane>=lanes)return;
    unsigned char select[64],best[64];int record=2147483647;
    U rng=((lane+1)*0x9e3779b9u^U(seed))|1u;
    int parent=lane%np;
    for(int t=0;t<nr;++t)select[t]=(lane%4==0?random_word(rng)%np:parent);
    for(int step=0;step<moves;++step){
        int t=(step+lane)%nr;
        if(step && step%nr==0 && random_word(rng)%2){
            for(int q=0;q<3;++q)select[random_word(rng)%nr]=random_word(rng)%np;
        }
        U rest[48];for(int w=0;w<nw;++w)rest[w]=0;
        for(int j=0;j<nr;++j)if(j!=t){
            const U* mask=masks+(j*np+select[j])*nw;
            for(int w=0;w<nw;++w)rest[w]|=mask[w];
        }
        int pick=select[t],value=2147483647;
        int offset=random_word(rng)%np;
        for(int j=0;j<np;++j){
            int option=(j+offset)%np,score=0;
            const U* mask=masks+(t*np+option)*nw;
            for(int w=0;w<nw;++w)score+=__popc(mask[w]&~rest[w]);
            if(score<value){value=score;pick=option;}
        }
        select[t]=pick;
        for(int w=0;w<nw;++w)value+=__popc(rest[w]);
        if(value<record){record=value;for(int j=0;j<nr;++j)best[j]=select[j];}
    }
    scores[lane]=record;
    for(int t=0;t<nr;++t)winners[lane*nr+t]=best[t];
}
