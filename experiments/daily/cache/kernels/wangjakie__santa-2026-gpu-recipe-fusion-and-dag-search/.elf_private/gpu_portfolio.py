"""Minimize the union of target proofs, then replay the resulting whole program."""
import argparse
from pathlib import Path
import os
import random
import time
import numpy as np
import torch
from gpu_frontier import merge
from private_core import (allocate,graph_from_tape,load_programs,load_puzzles,
                          schedule_rewrite,replay,write_submission)
from torch_device import Kernels

HERE=Path(__file__).resolve().parent


def cross(p,base,donors,engine,lanes,seed):
    initial=set(p.starts)
    targets=sorted(p.targets-initial)
    if not targets or len(targets)>64:return base,0,0
    graphs=[]
    catalog={}
    seen=set()
    for program in [base,*donors]:
        if len(program)>len(base)+30:continue
        graph=graph_from_tape(p,program)
        if len(graph)<=len(targets):return base,0,0
        signature=frozenset(graph.items())
        if signature in seen:continue
        seen.add(signature);graphs.append(graph)
        for x in graph:catalog.setdefault(x,len(catalog))
    if len(graphs)<2:return base,0,0
    paths=[]
    for g in graphs:
        proof={x:0 for x in initial}
        for t,(_,a,b) in g.items():
            proof[t]=proof[a]|proof[b]|(1<<catalog[t])
        paths.append([proof[t] for t in targets])
    common=0
    for t in range(len(targets)):
        shared=paths[0][t]
        for row in paths[1:]:shared&=row[t]
        common|=shared
    variable=[i for i in range(len(catalog)) if not (common>>i)&1]
    if not variable:return base,0,0
    nw=(len(variable)+31)//32
    if nw>48:return base,0,0
    nt,np_=len(targets),len(graphs)
    masks=np.zeros((nt,np_,nw),dtype=np.uint32)
    for j,row in enumerate(paths):
        for t,mask in enumerate(row):
            value=0
            for k,idx in enumerate(variable):
                if mask>>idx&1:value|=1<<k
            masks[t,j]=np.frombuffer(value.to_bytes(4*nw,"little"),dtype=np.uint32)
    device=torch.from_numpy(masks.view(np.int32)).to("cuda")
    scores=torch.empty(lanes,dtype=torch.int32,device="cuda")
    witnesses=torch.empty((lanes,nt),dtype=torch.uint8,device="cuda")
    engine.launch("portfolio",(lanes+127)//128,1,[device,nt,np_,nw,lanes,3*nt,seed,scores,witnesses])
    score=scores.cpu().numpy()+common.bit_count()
    candidates=np.flatnonzero(score<=len(base)+2)
    if not len(candidates):return base,lanes,0
    choices=witnesses[candidates.tolist()].cpu().numpy()
    rng=random.Random(seed)
    base_recipes={}
    for g in graphs:
        for t,rec in g.items():
            options=base_recipes.setdefault(t,[])
            if rec not in options:options.append(rec)
    best=base;unions=set();better_bounds=0
    for j in np.argsort(score[candidates],kind="stable"):
        which=choices[j]
        union=0
        for t,ix in enumerate(which):union|=paths[int(ix)][t]
        if union in unions:continue
        unions.add(union)
        if len(unions)>10:break
        if union.bit_count()<len(base):better_bounds+=1
        vals=[v for v,idx in catalog.items() if (union>>idx)&1]
        for attempt in range(3):
            got=initial.copy();graph={}
            if attempt:rng.shuffle(vals)
            while True:
                prev=len(got)
                for v in vals:
                    if v in got:continue
                    options=base_recipes[v]
                    if attempt and len(options)>1:rng.shuffle(options)
                    for rec in options:
                        _,a,b=rec
                        if a in got and b in got:
                            got.add(v);graph[v]=rec;break
                if p.targets<=got:break
                if prev==len(got):raise RuntimeError("A union of complete proofs was unreachable.")
            program=schedule_rewrite(p,graph,graphs[0])
            if program is not None and len(program)<len(best):
                replay(p,program);best=program
    return best,lanes,better_bounds


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--puzzles",type=Path,default=Path(os.environ.get("ELF_PUZZLES","puzzles.csv")))
    ap.add_argument("--baseline",type=Path,default=Path("santa-2026-fast-search.csv"))
    ap.add_argument("--donor",action="append",type=Path,default=[])
    ap.add_argument("--lanes",type=int,default=384)
    ap.add_argument("--seed",type=int,default=638521)
    ap.add_argument("--size",type=int,default=1000)
    ap.add_argument("--target",type=int,default=131000)
    args=ap.parse_args()
    ps=load_puzzles(args.puzzles)
    best=merge(ps,args.baseline,HERE)
    banks=[load_programs(f) for f in args.donor]
    rng=random.Random(args.seed);cases=ps.copy();rng.shuffle(cases)
    output=HERE/f"verified-gpu-portfolio-{args.seed}.csv"
    initial=sum(map(len,best.values()))
    engine=Kernels("portfolio.cu",("portfolio",))
    gain=changed=tests=checkpoint=0
    start=time.perf_counter()
    print("GPU proof union starts at",initial,flush=True)
    for i,p in enumerate(cases[:args.size],1):
        if initial-gain<=args.target:break
        old=best[p.id]
        found,num,_=cross(p,old,[b[p.id] for b in banks],engine,args.lanes,rng.randrange(2**30))
        tests+=num
        if len(found)<len(old):
            gain+=len(old)-len(found);changed+=1;best[p.id]=found
        if i%100==0:
            if gain>checkpoint:write_submission(output,ps,best);checkpoint=gain
            print(f"{i} cases, GPU portfolio saves {gain} in {changed} rows, score {initial-gain}, {tests} walks, wall {time.perf_counter()-start:.1f}s",flush=True)
    print("Verified",write_submission(output,ps,best),"GPU portfolio savings",gain,flush=True)

if __name__=="__main__":
    main()
