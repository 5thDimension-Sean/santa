// A word represents 32 different programs with different forbidden intermediates.
using U=unsigned;
const int MAXN=512;
__device__ __forceinline__ U sweep(const U* rules,int lo,int hi,U* reach,const U* allow,int n,int slot){
    U changed=0;
    for(int i=lo;i<hi;++i){
        U e=rules[i];
        int a=e&1023,b=(e>>10)&1023,t=e>>20;
        if(a==n)a=slot;if(b==n)b=slot;if(t==n)t=slot;
        U added=reach[a]&reach[b]&allow[t]&~reach[t];
        reach[t]|=added;changed|=added;
    }
    return changed;
}
extern "C" __global__ void closure(const U* direct,int nrule,const U* single,const int* hstart,
     const U* joint,const int* config,const int* roots,int nroots,const U* initial,
     int n,int first,int nwords,int nconfig,int stage,const int* groups,const int* bans,
     int njobs,U* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=njobs)return;
    int c=stage?groups[j]:j/nwords,w=j%nwords;
    int h=config[c*4],k=config[c*4+1],lo=config[c*4+2],hi=config[c*4+3];
    U allow[MAXN],reach[MAXN];
    for(int v=0;v<n+2;++v){allow[v]=~0u;reach[v]=0;}
    if(!stage){
        for(int v=0;v<n;++v){
            reach[v]=initial[v*nwords+w];
            if(v/32==w)allow[v]&=~(1u<<(v%32));
        }
    }else{
        for(int bit=0;bit<32;++bit)for(int b=0;b<3;++b){
            int ban=bans[(j*32+bit)*3+b];
            if(ban>=0)allow[ban]&=~(1u<<bit);
        }
        for(int v=0;v<first;++v)reach[v]=~0u;
        sweep(direct,0,nrule,reach,allow,n,n);
    }
    for(;;){
        U ch=0;
        if(h>=0)ch|=sweep(single,hstart[h],hstart[h+1],reach,allow,n,n);
        if(k>=0)ch|=sweep(single,hstart[k],hstart[k+1],reach,allow,n,n+1);
        ch|=sweep(joint,lo,hi,reach,allow,n,n);
        if(!stage && !ch)break;
        ch|=sweep(direct,0,nrule,reach,allow,n,n);
        if(!ch)break;
        // Subsequent sweeps must propagate base-value changes as well.
        while(sweep(direct,0,nrule,reach,allow,n,n)){}
    }
    U success=~0u;
    for(int i=0;i<nroots;++i)success&=reach[roots[i]];
    out[j]=success;
}
