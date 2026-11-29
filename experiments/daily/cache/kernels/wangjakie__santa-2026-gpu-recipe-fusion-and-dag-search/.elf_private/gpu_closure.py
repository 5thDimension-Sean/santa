"""Bit-parallel reachability with two optional helpers and three simultaneous bans."""
from collections import defaultdict
from itertools import combinations
import math
import random
import time
import numpy as np
import torch
from gpu_frontier import expression
from private_core import schedule_rewrite,replay


def try_closure(p,tape,prepared,engine,pair_limit,triple_limit,seed):
    vals,edges,offsets,roots,first,_,_,_=prepared
    # Find the original values by replaying the exact incumbent graph.
    from private_core import graph_from_tape
    n=len(graph_from_tape(p,tape))+first
    if n+2>512 or len(vals)==n:return tape,0,0.
    rng=random.Random(seed)
    single=[[] for _ in vals[n:]]
    joints=defaultdict(list)
    direct=[]
    per_target=[[] for _ in vals[:n]]
    for t in range(first,len(vals)):
        for e in edges[offsets[t]:offsets[t+1]]:
            a=e&2047;b=(e>>11)&2047;op=e>>22
            if a==0 and b==0 and op==0 and vals[t]!=2*vals[a]:continue
            extra=sorted({v for v in (t,a,b) if v>=n})
            row=(t,a,b,op)
            if not extra:
                direct.append(row)
                per_target[t].append((a,b))
            elif len(extra)==1:single[extra[0]-n].append(row)
            elif len(extra)==2:joints[(extra[0]-n,extra[1]-n)].append(row)
    def pack(row,h=-1,k=-1):
        def key(x):
            if x==h:return n
            if x==k:return n+1
            return x
        t,a,b,_=row
        return (key(t)<<20)|(key(b)<<10)|key(a)
    singles=[]
    hs=[0]
    helpful=[]
    for h,rows in enumerate(single):
        singles.extend(pack(row,n+h) for row in rows)
        hs.append(len(singles))
        if any(t<n for t,_,_,_ in rows) and any(t==n+h for t,_,_,_ in rows):
            helpful.append(h)
    if not helpful:return tape,0,0.
    active=set(helpful)
    linked=[(a,b) for a,b in joints if a in active or b in active]
    rng.shuffle(linked)
    configs=[(-1,-1)]+[(h,-1) for h in helpful]
    pairs=set(linked[:pair_limit//2])
    if len(helpful)>1:
        if math.comb(len(helpful),2)<=pair_limit:
            pairs.update(combinations(helpful,2))
        else:
            for _ in range(pair_limit*3):
                if len(pairs)>=pair_limit:break
                pairs.add(tuple(sorted(rng.sample(helpful,2))))
    configs+=sorted(pairs)
    joint=[]
    cf=[]
    for h,k in configs:
        lo=len(joint)
        if h>=0 and k>=0:
            joint.extend(pack(row,h+n,k+n) for row in joints.get((h,k),()))
        cf.extend((h,k,lo,len(joint)))
    # Compute the reference reachability masks once for every possible single ban.
    eligible=((1<<n)-1)^((1<<first)-1)
    for t in roots:eligible&=~(1<<t)
    reached=[eligible]*first+[0]*(n-first)
    while True:
        changed=False
        for v in range(first,n):
            r=reached[v]
            for a,b in per_target[v]:r|=reached[a]&reached[b]
            r&=~(1<<v)
            if r!=reached[v]:reached[v]=r;changed=True
        if not changed:break
    words=(n+31)//32
    initial=np.array([[(r>>(32*j))&0xffffffff for j in range(words)] for r in reached],dtype=np.uint32)
    def dev(x):
        ar=np.array(x).astype(np.uint32,copy=False).view(np.int32)
        return torch.from_numpy(ar).to("cuda")
    base=[dev([pack(r) for r in direct]),len(direct),dev(singles),dev(hs),dev(joint),
          dev(cf),dev(roots),len(roots),dev(initial),n,first,words,len(configs)]
    def launch(stage,groups,bans,jobs):
        out=torch.empty(jobs,device="cuda",dtype=torch.int32)
        args=[*base,stage,dev(groups),dev(bans),jobs,out]
        engine.launch("closure",(jobs+127)//128,1,args)
        return out.cpu().numpy().view(np.uint32)
    start=time.perf_counter()
    mask=launch(0,[],[],len(configs)*words).reshape(len(configs),words)
    # Each successful triple must first succeed as each of three single bans.
    groups=[]
    packs=[]
    amt=0
    for i,(h,k) in enumerate(configs):
        bits=int.from_bytes(mask[i].tobytes(),"little") & eligible
        needed=1+(h>=0)+(k>=0)
        if bits.bit_count()<needed:continue
        holes=[]
        while bits:
            low=bits&-bits;holes.append(low.bit_length()-1);bits-=low
        many=math.comb(len(holes),needed)
        if many<=triple_limit:
            trials=list(combinations(holes,needed))
        else:
            trials=list(dict.fromkeys(tuple(sorted(rng.sample(holes,needed))) for _ in range(triple_limit*2)))[:triple_limit]
        amt+=len(trials)
        for beg in range(0,len(trials),32):
            chunk=trials[beg:beg+32]
            rows=[list(v)+[-1]*(3-len(v)) for v in chunk]
            packs.append(rows+[[-1,-1,-1]]*(32-len(rows)))
            groups.append(i)
    if not groups:return tape,len(configs)*eligible.bit_count(),time.perf_counter()-start
    mask=launch(1,groups,packs,len(groups))
    best=tape
    for i,word in enumerate(mask):
        if not word:continue
        h,k=configs[groups[i]]
        rows=direct.copy()
        if h>=0:rows.extend(single[h])
        if k>=0:rows.extend(single[k]);rows.extend(joints.get((h,k),()))
        for j,bans in enumerate(packs[i]):
            if bans[0]<0:break
            if not (int(word)>>j)&1:continue
            blocked=set(bans)
            got=set(range(first));graph={}
            while True:
                before=len(got)
                for t,a,b,op in rows:
                    if t not in got and t not in blocked and a in got and b in got:
                        got.add(t);graph[vals[t]]=expression(op,vals[a],vals[b])
                if len(got)==before or all(t in got for t in roots):break
            if not all(t in got for t in roots):
                raise RuntimeError("CUDA reachability disagrees with the CPU reconstruction.")
            candidate=schedule_rewrite(p,graph,graph_from_tape(p,tape))
            if candidate is not None and len(candidate)<len(best):
                replay(p,candidate)
                return candidate,len(configs)*eligible.bit_count()+amt,time.perf_counter()-start
    return best,len(configs)*eligible.bit_count()+amt,time.perf_counter()-start
