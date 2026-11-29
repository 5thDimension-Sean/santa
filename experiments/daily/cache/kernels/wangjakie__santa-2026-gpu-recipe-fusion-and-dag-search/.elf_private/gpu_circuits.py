"""Run parallel whole-program arithmetic rewrites on a PyTorch CUDA stream."""
import argparse
from collections import Counter
import os
from pathlib import Path
import random
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from gpu_frontier import expression, merge
from private_core import (allocate,graph_from_tape,load_programs,load_puzzles,
                          schedule_rewrite,replay,topological_order,write_submission)
from torch_device import Kernels

HERE=Path(__file__).resolve().parent


def domain(p,source,donors,seed,budget,executable,extra=()):
    rng=random.Random(seed)
    reference=graph_from_tape(p,source)
    goals=sorted(p.targets)
    rng.shuffle(goals)
    seq=topological_order(reference,p.starts,goals)
    if not seq or len(seq)==len(p.targets.difference(p.starts)):return None
    base=len(set(p.starts))
    original=list(dict.fromkeys([*p.starts,*seq]))
    vals=dict.fromkeys(original)
    for tape in donors:
        if tape!=source and len(tape)<=len(source)+30:
            vals.update(dict.fromkeys(graph_from_tape(p,tape)))
    vals.update(dict.fromkeys(extra))
    text=f"{len(vals)} {budget} {seed} {p.limit}\n"+" ".join(map(str,vals))+"\n"
    lines=subprocess.run([str(executable)],input=text,text=True,capture_output=True,check=True).stdout.splitlines()
    vals=list(map(int,lines[0].split()[1:]))
    if len(vals)>1536:return None
    ids={x:i for i,x in enumerate(vals)}
    choices=[{} for _ in vals]
    for line in lines[1:-1]:
        t,a,b,op=map(int,line.split())
        if t>=base:
            choices[t].setdefault((a,b),op)
    # Seed all incumbent and additional integers with valid producers.
    depth=[0]*base+[1]*len(seq)+[1000000]*(len(vals)-len(original))
    for v in seq:
        _,a,b=reference[v]
        depth[ids[v]]=1+max(depth[ids[a]],depth[ids[b]])
    for _ in range(6):
        for i in range(len(original),len(vals)):
            if choices[i]:
                depth[i]=min(depth[i],min(max(depth[a],depth[b])+1 for a,b in choices[i]))
    edges=[]
    offsets=[0]
    varying=[]
    for i,v in enumerate(vals):
        rules=[]
        if i>=base and v in reference:
            symbol,x,y=reference[v]
            op={"+":0,"-":1,"*":3,"/":4}[symbol]
            rules.append((ids[x],ids[y],op))
        possible=[(a,b,op) for (a,b),op in choices[i].items()
                  if depth[a]<1000000 and depth[b]<1000000]
        if i>=len(original):
            possible.sort(key=lambda rec:(max(depth[rec[0]],depth[rec[1]]),rng.random()))
        for a,b,op in possible:
            if rules:
                x,y,z=rules[0]
                if {x,y}=={a,b}:continue
            rules.append((a,b,op))
        if len(rules)>1:varying.append(i)
        edges.extend(a|(b<<11)|(op<<22) for a,b,op in rules)
        offsets.append(len(edges))
    if not varying:return None
    macros,macro_index=repair_moves(vals,edges,offsets,base,len(original),goals,rng)
    return vals,edges,offsets,[ids[v] for v in goals],base,varying,macros,macro_index


def repair_moves(vals,edges,offsets,base,norig,goals,rng):
    """Build coordinated alternatives that remove a value from every immediate user."""
    rules=[]
    children=[set() for v in vals]
    ancestry=[0]*len(vals)
    for t in range(len(vals)):
        pairs=[(edge&2047,(edge>>11)&2047) for edge in edges[offsets[t]:offsets[t+1]]]
        rules.append(pairs)
        if base<=t<norig:
            a,b=pairs[0]
            children[a].add(t)
            children[b].add(t)
            ancestry[t]=ancestry[a]|ancestry[b]|(1<<a)|(1<<b)
    grouped={}
    targets=set(goals)
    for hole in range(base,norig):
        if vals[hole] in targets or not children[hole]:continue
        alternatives=[]
        helpers=set()
        for t in children[hole]:
            by_helper={}
            for c,(a,b) in enumerate(rules[t][1:],1):
                if hole in (a,b) or t in (a,b):continue
                if any((ancestry[x]>>t)&1 for x in (a,b) if x<norig):continue
                new={x for x in (a,b) if x>=norig}
                if len(new)>1:continue
                h=next(iter(new),-1)
                by_helper.setdefault(h,[]).append(c)
                if h>=0:helpers.add(h)
            if not by_helper:break
            alternatives.append((t,by_helper))
        if len(alternatives)!=len(children[hole]):continue
        if all(-1 in options for _,options in alternatives):helpers.add(-1)
        for h in helpers:
            if any(h not in choices and -1 not in choices for _,choices in alternatives):continue
            maker=[]
            if h>=0:
                for c,(a,b) in enumerate(rules[h]):
                    if a>=norig or b>=norig or hole in (a,b):continue
                    if ((ancestry[a]|ancestry[b])>>hole)&1:continue
                    maker.append(c)
                if not maker:continue
            for _ in range(2):
                edits=[]
                uses_h=False
                for node,options in alternatives:
                    choose_h=h in options and (h<0 or -1 not in options or rng.random()<.8)
                    key=h if choose_h else -1
                    edits.append((node,rng.choice(options[key])))
                    uses_h|=key>=0
                if uses_h:edits.append((h,rng.choice(maker)))
                if h>=0 and not uses_h:continue
                if len(edits)<=12:grouped.setdefault(h,set()).add((hole,tuple(edits)))
    metadata=[]
    payload=[]
    for key,group in sorted(grouped.items()):
        start=len(metadata)
        end=start+len(group)
        for hole,edits in sorted(group):
            metadata.append((hole,len(payload),len(edits),start,end))
            payload.extend(v|(choice<<12) for v,choice in edits)
    return np.asarray(metadata,dtype=np.int32).reshape(-1,5),np.asarray(payload,dtype=np.int32)


def search(p,tape,prepared,engine,lanes,rounds,seed):
    vals,edges,offsets,roots,base,varying,macros,payload=prepared
    n=len(vals)
    def device(data):
        return torch.tensor(data,dtype=torch.int32,device="cuda")
    current=torch.zeros((n,lanes),dtype=torch.int16,device="cuda")
    winners=torch.zeros_like(current)
    scores=torch.full((lanes,),len(tape),dtype=torch.int32,device="cuda")
    valid=torch.zeros_like(scores)
    args=[device(edges),device(offsets),device(roots),len(roots),base,n,
          device(varying),len(varying),rounds,len(tape),lanes,seed,current,winners,scores,valid,
          device(macros),device(payload),len(macros)]
    engine.sync()
    start=time.perf_counter()
    engine.launch("walk",(lanes+127)//128,1,args)
    engine.sync()
    elapsed=time.perf_counter()-start
    scores=scores.cpu().numpy()
    count=int(valid.sum().item())
    best=tape
    tries=np.flatnonzero(scores<len(tape))
    if len(tries):
        winners=winners[:,tries.tolist()].cpu().numpy()
        seen=set()
        for j in np.argsort(scores[tries],kind="stable"):
            lane=tries[j]
            if scores[lane]>=len(best):break
            codes=winners[:,j]
            signature=codes.tobytes()
            if signature in seen:continue
            seen.add(signature)
            graph={}
            for i in range(base,n):
                if offsets[i]==offsets[i+1]:continue
                edge=edges[offsets[i]+int(codes[i])]
                graph[vals[i]]=expression(edge>>22,vals[edge&2047],vals[(edge>>11)&2047])
            order=topological_order(graph,p.starts,p.targets)
            if order is None or len(order)!=scores[lane]:
                raise RuntimeError("The GPU walk and independent graph traversal disagree.")
            found=schedule_rewrite(p,graph,graph_from_tape(p,tape))
            if found is not None and len(found)<len(best):
                replay(p,found)
                best=found
    return best,count,elapsed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--puzzles",type=Path,default=Path(os.environ.get("ELF_PUZZLES","puzzles.csv")))
    ap.add_argument("--baseline",type=Path,default=Path("santa-2026-fast-search.csv"))
    ap.add_argument("--donor",action="append",type=Path,default=[])
    ap.add_argument("--output",type=Path,default=None)
    ap.add_argument("--seed",type=int,default=91527)
    ap.add_argument("--size",type=int,default=1000)
    ap.add_argument("--min-length",type=int,default=0)
    ap.add_argument("--lanes",type=int,default=512)
    ap.add_argument("--rounds",type=int,default=48)
    ap.add_argument("--budget",type=int,default=120)
    ap.add_argument("--domains",type=Path,default=None,help="Optional earlier exchange proposals in JSON format.")
    ap.add_argument("--workers",type=int,default=3,help="Parallel CPU producers for the CUDA search.")
    ap.add_argument("--method",choices=["walk","closure","greedy"],default="walk")
    ap.add_argument("--pairs",type=int,default=1200)
    ap.add_argument("--triples",type=int,default=60)
    ap.add_argument("--target",type=int,default=131000)
    args=ap.parse_args()
    binary="joint_domains_factor" if args.budget<0 else "joint_domains"
    executable=HERE/(binary+(".exe" if os.name=="nt" else ""))
    cpp=HERE/"joint_domains.cpp"
    if not executable.exists() or executable.stat().st_mtime<cpp.stat().st_mtime:
        subprocess.run(["g++","-O3","-std=c++17",str(cpp),"-o",str(executable)],check=True)
    puzzles=load_puzzles(args.puzzles)
    best=merge(puzzles,args.baseline,HERE)
    donors=[load_programs(f) for f in args.donor]
    if args.domains:
        import json
        extra={k:list(dict.fromkeys(h for _,h in pairs)) for k,pairs in json.loads(args.domains.read_text()).items()}
    else:extra={}
    cases=[p for p in puzzles if len(best[p.id])>=args.min_length]
    rng=random.Random(args.seed)
    rng.shuffle(cases)
    output=args.output or HERE/f"verified-gpu-circuits-{args.seed}.csv"
    start=time.perf_counter()
    initial=sum(map(len,best.values()))
    if args.method=="closure":
        from gpu_closure import try_closure
        engine=Kernels("closure.cu",("closure",))
    elif args.method=="greedy":
        from gpu_greedy import search_greedy
        engine=Kernels("greedy_cuda.cu",("greedy",))
    else:engine=Kernels("circuit_walk.cu",("walk",))
    gain=valid=changes=checkpoint=0
    gpu_time=0.
    print(f"Parallel circuit search starts at {initial}",flush=True)
    selected=cases[:args.size]
    seeds=[rng.randrange(2**30) for _ in selected]
    pool=ProcessPoolExecutor(args.workers) if args.workers>0 else None
    pending={}
    def prepare(j):
        p=selected[j]
        args_dom=(p,best[p.id],[bank[p.id] for bank in donors],seeds[j],args.budget,executable,extra.get(p.id,()))
        return pool.submit(domain,*args_dom) if pool else domain(*args_dom)
    ahead=max(1,args.workers*2)
    for j in range(min(ahead,len(selected))):pending[j]=prepare(j)
    for i,p in enumerate(selected,1):
        tape=best[p.id]
        seed=seeds[i-1]
        current=pending.pop(i-1)
        prepared=current.result() if pool else current
        if i-1+ahead<len(selected):pending[i-1+ahead]=prepare(i-1+ahead)
        if prepared:
            if args.method=="closure":
                result,hits,seconds=try_closure(p,tape,prepared,engine,args.pairs,args.triples,seed)
            elif args.method=="greedy":
                result,hits,seconds=search_greedy(p,tape,prepared,engine,args.lanes,seed)
            else:
                result,hits,seconds=search(p,tape,prepared,engine,args.lanes,args.rounds,seed)
            if len(result)<len(tape):
                gain+=len(tape)-len(result)
                changes+=1
                best[p.id]=result
            gpu_time+=seconds
            valid+=hits
        if i%25==0 or initial-gain<=args.target:
            if checkpoint!=gain:
                write_submission(output,puzzles,best)
                checkpoint=gain
            unit={"closure":"tested deletions","walk":"admissible proposals","greedy":"deletion orders"}[args.method]
            print(f"{i} cases, {initial-gain} instructions, GPU saved {gain} on {changes} rows, {valid} {unit}, search {gpu_time:.2f}s, wall {time.perf_counter()-start:.1f}s",flush=True)
        if initial-gain<=args.target:break
    if pool:pool.shutdown(cancel_futures=True)
    print("Verified",write_submission(output,puzzles,best),"GPU savings",gain,"on",changes,"puzzles",flush=True)


if __name__=="__main__":
    main()
