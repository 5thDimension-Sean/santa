"""Jointly select helper values with randomized deletion orders on CUDA."""
import time
import torch
import numpy as np
from gpu_frontier import expression
from private_core import schedule_rewrite,graph_from_tape,replay


def search_greedy(p,tape,prepared,engine,lanes,seed):
    vals,edges,offsets,roots,first,_,_,_=prepared
    n=len(vals);original=first+len(graph_from_tape(p,tape))
    if n>1536:return tape,0,0.
    goals=set(roots)
    selectable=((1<<original)-1)^((1<<first)-1)
    for t in goals:selectable&=~(1<<t)
    rules=[[(edges[j]&2047,(edges[j]>>11)&2047,edges[j]>>22)
            for j in range(offsets[i],offsets[i+1])] for i in range(n)]
    # Simulate every single original-value deletion at once with Python integer bitsets.
    # A value mandatory in the complete library stays mandatory in every subset.
    seen=[selectable]*first+[0]*(n-first)
    while True:
        changes=0
        for t in range(first,n):
            previous=seen[t]
            m=previous
            for a,b,_ in rules[t]:m|=seen[a]&seen[b]
            if t<original:m&=~(1<<t)
            if m!=previous:seen[t]=m;changes+=1
        if not changes:break
    possible=selectable
    for t in goals:possible&=seen[t]
    removable=[i for i in range(first,original) if (possible>>i)&1]
    if not removable:return tape,0,0.
    candidates=removable+list(range(original,n))
    m=len(candidates)
    def tensor(x):return torch.as_tensor(x,dtype=torch.int32,device="cuda")
    generator=torch.Generator(device="cuda").manual_seed(seed)
    noise=torch.rand((m,lanes),generator=generator,device="cuda")
    # Remove a varying fraction of the new library first, then challenge originals.
    bias=torch.linspace(-0.75,0.85,lanes,device="cuda")
    noise[len(removable):]+=bias
    orders=torch.argsort(noise,dim=0).to(torch.int32).contiguous()
    scores=torch.full((lanes,),len(tape),dtype=torch.int32,device="cuda")
    result=torch.zeros(((n+31)//32,lanes),dtype=torch.int32,device="cuda")
    args=[tensor(edges),tensor(offsets),tensor(roots),len(roots),first,n,original,orders,
          tensor(candidates),m,lanes,seed,len(tape),scores,result]
    engine.sync();start=time.perf_counter()
    engine.launch("greedy",(lanes+127)//128,1,args)
    engine.sync();elapsed=time.perf_counter()-start
    scores=scores.cpu().numpy()
    winners=np.flatnonzero(scores<len(tape))
    best=tape
    if len(winners):
        masks=result[:,winners.tolist()].cpu().numpy().view(np.uint32)
        for j in np.argsort(scores[winners],kind="stable"):
            if scores[winners[j]]>=len(best):break
            allowed=int.from_bytes(masks[:,j].copy().tobytes(),"little")
            reached=set(range(first));graph={}
            while True:
                before=len(reached)
                for v in range(first,n):
                    if not ((allowed>>v)&1) or v in reached:continue
                    for a,b,op in rules[v]:
                        if a in reached and b in reached:
                            graph[vals[v]]=expression(op,vals[a],vals[b]);reached.add(v);break
                if goals<=reached:break
                if len(reached)==before:raise RuntimeError("CPU replay disagrees with CUDA.")
            solution=schedule_rewrite(p,graph,graph_from_tape(p,tape))
            if solution is not None and len(solution)<len(best):
                replay(p,solution)
                best=solution
    return best,lanes,elapsed
