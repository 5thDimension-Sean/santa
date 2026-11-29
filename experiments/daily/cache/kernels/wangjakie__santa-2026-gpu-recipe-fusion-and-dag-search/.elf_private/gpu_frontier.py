"""Exact bidirectional arithmetic synthesis for the Santa 2026 Elf Calculator."""
import argparse
import ctypes
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from private_core import allocate, exact_value, graph_from_tape, load_programs, load_puzzles, pressure_allocate, repair_schedule, replay, schedule_rewrite, topological_order, write_submission
from torch_device import Kernels

I = np.int32
U = np.int64
HERE = Path(__file__).resolve().parent


def expression(op, a, b):
    return ("+", a, b) if op == 0 else (
        ("-", a, b), ("-", b, a), ("*", a, b), ("/", a, b), ("/", b, a)
    )[op - 1]


def expand(values, base, first_ids, second_ids, limit, triangular=False,witnesses=1):
    """Keep the first exact construction of each positive, bounded result."""
    if triangular:
        left, right = np.tril_indices(len(values))
        right = second_ids[right]
    else:
        left = np.repeat(np.arange(len(values), dtype=I), len(second_ids))
        right = np.tile(second_ids, len(values))
    a, b = values[left], base[right]
    out = np.zeros(len(left), dtype=U)
    np.multiply(a, b, out=out, where=a <= limit // b)
    arrays = [values]
    parents = [np.arange(len(values), dtype=I)]
    partners = [first_ids]
    operations = [np.full(len(values), -1, dtype=np.int8)]
    for op, result in enumerate((a+b, a-b, b-a, out, np.where(a%b==0,a//b,0), np.where(b%a==0,b//a,0))):
        valid = (result>0) & (result<=limit) & (result!=a) & (result!=b)
        arrays.append(result[valid])
        parents.append(left[valid])
        partners.append(right[valid])
        operations.append(np.full(int(valid.sum()), op, dtype=np.int8))
    every=np.concatenate(arrays)
    if witnesses==1:
        unique,keep=np.unique(every,return_index=True)
    else:
        order=np.argsort(every,kind="stable")
        sorted_values=every[order]
        take=np.ones(len(order),dtype=bool)
        take[witnesses:]=sorted_values[witnesses:]!=sorted_values[:-witnesses]
        keep=order[take];unique=every[keep]
    return unique, np.concatenate(parents)[keep].astype(I), np.concatenate(partners)[keep].astype(I), np.concatenate(operations)[keep]


def subgraphs(graph, puzzle):
    uses = Counter(x for _, a, b in graph.values() for x in (a,b))
    uses.update(puzzle.targets)
    for root in graph:
        lost, cut, stack = Counter(), {root}, [root]
        while stack:
            node = stack.pop()
            for x in graph[node][1:]:
                lost[x] += 1
                if x in graph and x not in cut and lost[x] == uses[x]:
                    cut.add(x)
                    stack.append(x)
        if len(cut) < 3:
            continue
        forbidden = set(cut)
        for x, (_, a, b) in graph.items():
            if a in forbidden or b in forbidden:
                forbidden.add(x)
        leaves = sorted({x for node in cut for x in graph[node][1:] if x not in cut},
                        key=lambda x: (-lost[x], x))
        yield root, cut, forbidden, leaves


def reverse_queries(target, anchors, limit):
    yield target, 0, -1
    seen = {target}
    for f in anchors:
        for op, w in enumerate((target-f, target+f, f-target,
                                target//f if target%f==0 else 0, target*f,
                                f//target if f%target==0 else 0)):
            if 0 < w <= limit and w != f and w not in seen:
                seen.add(w)
                yield w, f, op


def exterior(target,atoms,extra_depth,limit,first,fa,fb,op,allowed,base,rng):
    """Enumerate exact inverse expressions, preserving how to reconstruct each suffix."""
    initial=list(reverse_queries(target,atoms,limit))
    used={w for w,_,_ in initial}
    for w,f,kind in initial:
        yield w,[] if kind<0 else [(target,f,kind,None)]
    if not extra_depth:return
    options=[]
    for w,f,kind in initial[1:]:
        for z,h,second in reverse_queries(w,atoms[:8],limit):
            if second<0 or z in used:continue
            used.add(z)
            # Favor exact products and quotients, with a random sample of additive paths.
            rank=int(kind in (3,4,5))+int(second in (3,4,5))
            options.append((rank+rng.random(),z,[(w,h,second,None),(target,f,kind,None)]))
    # A newly constructed divisor can provide a useful route through a large target.
    exact=(target%first==0) & (first!=target) & (first!=1) & (op>=0) & allowed[fa] & allowed[fb]
    for idx in np.flatnonzero(exact):
        factor=int(first[idx]);z=target//factor
        if z in used or z==factor:continue
        used.add(z)
        options.append((3+rng.random(),z,[(target,factor,3,(int(op[idx]),int(base[fa[idx]]),int(base[fb[idx]])))]))
    options.sort(key=lambda item:-item[0])
    for _,w,path in options[:extra_depth]:yield w,path


def combine_rewrites(p,reference,source,best,moves,rng):
    """Try coordinated near-neutral edits that create or release the same helper."""
    groups=defaultdict(list)
    for i,(_,_,_,keys) in enumerate(moves):
        for key in keys:groups[key].append(i)
    incumbent=graph_from_tape(p,best)
    trials=set()
    for group in groups.values():
        if len(group)<2:continue
        # Keep low-cost moves and a sample with different roots.
        rng.shuffle(group)
        group.sort(key=lambda i:moves[i][2])
        alternatives={}
        for i in group:
            alternatives.setdefault(moves[i][0],[]).append(i)
        roots=list(alternatives)
        if len(roots)<2:continue
        for j,v in enumerate(roots):
            for w in roots[:j]:
                for a in alternatives[v][:3]:
                    for b in alternatives[w][:3]:
                        trials.add(tuple(sorted((a,b))))
        if len(roots)>2:
            for _ in range(min(12,len(roots)*2)):
                selected=rng.sample(roots,min(len(roots),rng.choice((3,4,5))))
                trials.add(tuple(sorted(rng.choice(alternatives[root][:4]) for root in selected)))
    ranked=list(trials);rng.shuffle(ranked)
    ranked.sort(key=lambda indices:sum(moves[i][2] for i in indices))
    for choice in ranked[:160]:
        trial=incumbent.copy()
        for i in choice:trial.update(moves[i][1])
        order=topological_order(trial,p.starts,p.targets)
        if order is None or len(order)>=len(best):continue
        candidate=schedule_rewrite(p,trial,reference)
        if candidate is not None and len(candidate)<len(best):
            replay(p,candidate);best=candidate;incumbent=graph_from_tape(p,best)
    return best


def improve(p, source, kernels, opts, rng):
    graph = graph_from_tape(p, source)
    base = np.array(list(dict.fromkeys([*p.starts,*graph])), dtype=U)
    ids = {int(x):i for i,x in enumerate(base)}
    n = len(base)
    degree = Counter(y for _, a, b in graph.values() for y in (a,b))
    popular = sorted(ids, key=lambda x: (-degree[x],rng.random()))
    probes = list(dict.fromkeys([*p.starts,*popular[:opts.anchors//2],*sorted(ids)[:4],*rng.sample(list(ids), n)]))
    all_ids = np.arange(n, dtype=I)
    global_ids=all_ids
    if opts.rhs=="shared":
        global_ids=np.array([i for i,x in enumerate(ids) if x in p.starts or degree[x]>=2 or rng.random()<0.20],dtype=I)
    elif opts.rhs=="prefix":
        global_ids=all_ids[:max(len(p.starts),int(n*.65))]
    eligible=set(int(i) for i in global_ids)
    anchor = np.array([ids[x] for x in probes if ids[x] in eligible][:opts.anchors], dtype=I)
    k = len(anchor)
    nw=getattr(kernels,"witnesses",1)
    first, fa, fb, fo = expand(base[global_ids],base,global_ids,global_ids,p.limit,True,nw)
    fa=global_ids[fa]
    fc = (fo>=0).astype(I)
    if opts.wide and len(global_ids)!=len(all_ids):
        lhs_values,lhs_a,lhs_b,lhs_op=expand(base,base,all_ids,all_ids,p.limit,True)
        lhs_cost=(lhs_op>=0).astype(I)
    else:lhs_values,lhs_a,lhs_b,lhs_op,lhs_cost=first,fa,fb,fo,fc
    m = len(first)
    regions, permitted, goals, qroots, extras, suffix = [], [], [], [], [], []
    lefts, costs, offsets = [], [], [0]
    for target, cut, forbidden, leaves in subgraphs(graph, p):
        if len(cut)<max(opts.min_cut,4 if opts.wide else 3):
            continue
        atoms = list(dict.fromkeys([*leaves,*p.starts,*popular]))
        atoms = [x for x in atoms if x not in forbidden][:opts.width]
        if not atoms:
            continue
        local_ids = np.array([ids[x] for x in atoms], dtype=I)
        lv, la, lb, lo = expand(base[local_ids],base,local_ids,local_ids,p.limit,True)
        la = local_ids[la]
        # Keep low-cost inputs first so duplicate results prefer shorter recipes.
        sort = np.argsort(lo>=0,kind="stable")
        lv, la, lb, lo = (v[sort] for v in (lv, la, lb, lo))
        vv, va, vb, vo = expand(lv,base,np.zeros(len(lv),dtype=I),local_ids,p.limit)
        cost = (lo[va]>=0).astype(I) + (vo>=0).astype(I)
        if opts.wide:
            # Attach every legal one-operation left branch for this cut.
            available=np.array([x not in forbidden for x in ids])
            selected=np.flatnonzero(available[lhs_a]&available[lhs_b])
            va=np.concatenate([va,len(lv)+np.arange(len(selected),dtype=I)])
            vb=np.concatenate([vb,np.zeros(len(selected),dtype=I)])
            vo=np.concatenate([vo,np.full(len(selected),-1,dtype=np.int8)])
            vv=np.concatenate([vv,lhs_values[selected]])
            cost=np.concatenate([cost,lhs_cost[selected]])
            lv,la,lb,lo=(np.concatenate([a,b[selected]]) for a,b in ((lv,lhs_values),(la,lhs_a),(lb,lhs_b),(lo,lhs_op)))
        index = len(regions)
        regions.append((target,len(cut),forbidden,lv,la,lb,lo,vv,va,vb,vo))
        permitted.append([x not in forbidden for x in ids])
        lefts.append(vv)
        costs.append(cost)
        offsets.append(offsets[-1]+len(vv))
        outer_atoms=list(dict.fromkeys([*atoms,*[x for x in probes if x not in forbidden]]))
        allow=np.asarray(permitted[-1],dtype=bool)
        deep=getattr(opts,"deep",0) if len(cut)>=5 else 0
        for w,path in exterior(target,outer_atoms[:opts.outer] if len(cut)>=4 else [],deep,p.limit,
                               lhs_values,lhs_a,lhs_b,lhs_op,allow,base,rng):
            goals.append(w)
            qroots.append(index)
            extras.append(len(path)+sum(recipe is not None for _,_,_,recipe in path))
            suffix.append(path)
    if not regions:
        return source,0,0
    device = kernels.device
    def tensor(x, dtype=I):
        return torch.from_numpy(np.asarray(x,dtype=dtype)).to(device)
    cap = opts.hits
    nr = len(regions)
    shard = min(opts.shard,k)
    while nw>1 and shard>1 and (1<<(m*(1+6*shard)).bit_length())*(8+4*nw)>256*1024*1024:
        shard=max(1,shard//2)
    capacity = 1 << (m*(1+6*shard)).bit_length()
    table = torch.zeros(capacity, dtype=torch.int64, device=device)
    recipes = torch.full((capacity*nw,),-1,dtype=torch.int32,device=device)
    counts = torch.zeros((nr,9),dtype=torch.int32,device=device)
    hits = torch.zeros((nr,9,cap,4),dtype=torch.int32,device=device)
    limit = ctypes.c_uint64(p.limit)
    anchors = tensor(anchor)
    build_arg1 = [tensor(first,U),m,tensor(base,U)]
    args = [tensor(np.concatenate(lefts),U),tensor(np.concatenate(costs)),tensor(offsets),
            tensor(qroots),tensor(goals,U),tensor(extras),tensor([r[1]+(2 if opts.joint or opts.batch_joint else int(opts.neutral>0)) for r in regions]),
            tensor(permitted,np.uint8),n,tensor(fa),tensor(fb),tensor(fc),m]
    kernels.sync()
    start=time.perf_counter()
    for start_anchor in range(0,k,shard):
        chosen=anchors[start_anchor:start_anchor+shard]
        size=len(chosen)
        if start_anchor:
            table.zero_()
            recipes.fill_(-1)
        suffix_args=[chosen,size,table,recipes,capacity-1,limit,cap,counts,hits]
        kernels.launch("build",(m*size+127)//128,1,[*build_arg1,chosen,size,limit,table,recipes,capacity-1])
        for i in range(0,len(goals),32):
            block=qroots[i:i+32]
            gx=(max(len(lefts[r]) for r in block)+127)//128
            kernels.launch("match",gx,len(block),[*args,*suffix_args,i,start_anchor,k])
    kernels.sync()
    elapsed=time.perf_counter()-start
    counts, hits = counts.cpu().numpy(), hits.cpu().numpy()
    best = source
    neutral_left=opts.neutral
    reference=graph
    moves=[]
    sparse=[]
    for r,(target,_,forbidden,lv,la,lb,lo,vv,va,vb,vo) in enumerate(regions):
        changed = False
        signatures=set()
        collected=0
        for cost in np.flatnonzero(counts[r]):
            for query,left,desc,op in hits[r,cost,:min(cap,counts[r,cost])].tolist():
                base_graph=reference if opts.joint else graph
                trial = base_graph.copy()
                patch={}
                def add(value,kind,a,b):
                    if kind>=0 and (value not in ids or value in forbidden):
                        new=expression(kind,int(a),int(b))
                        trial[value]=new
                        if base_graph.get(value)!=new:patch[value]=new
                l = left-offsets[r]
                parent = va[l]
                add(int(lv[parent]),lo[parent],base[la[parent]],base[lb[parent]])
                x = int(vv[l])
                add(x,vo[l],lv[parent],base[vb[l]])
                i = desc if desc<m else (desc-m)//(6*k)
                y=int(first[i])
                add(y,fo[i],base[fa[i]],base[fb[i]])
                if desc>=m:
                    a=y
                    b=int(base[anchor[((desc-m)//6)%k]])
                    op2=(desc-m)%6
                    y=exact_value(*expression(op2,a,b))
                    add(y,op2,a,b)
                w=goals[query]
                add(w,op,x,y)
                for output,fixed,outer,maker in suffix[query]:
                    if maker is not None:add(fixed,*maker)
                    add(output,outer,w,fixed)
                    w=output
                if opts.joint or opts.batch_joint:
                    signature=frozenset(patch.items())
                    if not signature or signature in signatures:continue
                    signatures.add(signature)
                if opts.batch_joint:
                    if len(signatures)<=96:sparse.append((target,patch))
                    continue
                order=topological_order(trial,p.starts,p.targets)
                if order is None:continue
                if opts.joint and len(order)<=len(source)+1 and collected<28:
                    kept=set(order)
                    added=kept-reference.keys()
                    lost=reference.keys()-kept
                    touched=lost|set(patch)
                    release=Counter(x for v in touched if v in reference for x in reference[v][1:])
                    release.subtract(x for v in touched if v in kept for x in trial[v][1:])
                    keys=[(1,v) for v in added]+[(0,v) for v,c in release.items() if c>0 and v in reference and v in kept]
                    if keys:
                        moves.append((target,patch,len(order)-len(source),keys));collected+=1
                if len(order)>len(best) or (len(order)==len(best) and not neutral_left):continue
                if len(order)<len(best):
                    program=schedule_rewrite(p,trial,graph)
                else:
                    program=repair_schedule(p,trial,graph)
                    if program is None:program=allocate(trial,p.starts,p.targets,p.registers)
                    if program is None:program=pressure_allocate(p,trial)
                same_length=(program is not None and len(program)==len(best) and neutral_left>0)
                novel=same_length and any(v not in graph for v in trial)
                if program is not None and (len(program)<len(best) or novel):
                    replay(p,program)
                    rebuilt=graph_from_tape(p,program)
                    if same_length:
                        if not (rebuilt.keys()-graph.keys()):continue
                        neutral_left-=1
                    graph=rebuilt
                    best,changed=program,True
                    if not opts.joint:break
            if changed and not opts.joint:
                break
    if opts.joint:
        best=combine_rewrites(p,reference,source,best,moves,rng)
    if opts.batch_joint and sparse:
        best=kernels.scorer.optimize(p,source,reference,sparse,rng,opts.pair_budget)
    return best,elapsed,int(counts.sum())


def merge(puzzles,baseline,folder):
    best=load_programs(baseline)
    for file in sorted(folder.glob("verified-*.csv")):
        rows=load_programs(file)
        for p in puzzles:
            if len(rows[p.id]) < len(best[p.id]):
                replay(p,rows[p.id])
                best[p.id]=rows[p.id]
    return best


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--puzzles",type=Path,default=Path(os.environ.get("ELF_PUZZLES","puzzles.csv")))
    parser.add_argument("--baseline",type=Path,default=Path("santa-2026-fast-search.csv"))
    parser.add_argument("--output",type=Path,default=None)
    parser.add_argument("--backend",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--seed",type=int,default=76191)
    parser.add_argument("--width",type=int,default=9)
    parser.add_argument("--anchors",type=int,default=16)
    parser.add_argument("--outer",type=int,default=5)
    parser.add_argument("--deep",type=int,default=0,help="Additional two-operation inverse suffixes per larger cut.")
    parser.add_argument("--hits",type=int,default=6)
    parser.add_argument("--wide",action="store_true",help="Enumerate all legal one-operation left branches for each larger cut.")
    parser.add_argument("--shard",type=int,default=32,help="Maximum global anchors per device hash table.")
    parser.add_argument("--witnesses",type=int,choices=(1,2,3,4),default=1,
                        help="Retain alternative operand choices for each exact dictionary value.")
    parser.add_argument("--rhs",choices=["all","shared","prefix"],default="all",
                        help="Change the right-hand dictionary to expose alternative producers masked by a deleted value.")
    parser.add_argument("--min-cut",type=int,default=3)
    parser.add_argument("--neutral",type=int,default=0,help="Retain up to this many new equal-length subcircuits per puzzle.")
    parser.add_argument("--joint",action="store_true",help="Combine GPU edits across roots that introduce or release the same helper.")
    parser.add_argument("--batch-joint",action="store_true",help="Score entire sparse multi-root dependency rewrites on CUDA.")
    parser.add_argument("--pair-budget",type=int,default=15000)
    parser.add_argument("--audit",action="store_true",help="Time and compare CUDA sparse scores with a serial native implementation.")
    parser.add_argument("--cpu-threshold",type=int,default=0,help="Route smaller sparse batches through the native serial scorer.")
    parser.add_argument("--export-proposals",type=Path,default=None,help="Stream GPU candidate arithmetic rules to a private JSONL file.")
    parser.add_argument("--parents-out",type=Path,default=None,help="Save the equally short alternative parents for a later pass.")
    parser.add_argument("--size",type=int,default=1000)
    parser.add_argument("--target",type=int,default=131000)
    opts=parser.parse_args()
    puzzles=load_puzzles(opts.puzzles)
    best=merge(puzzles,opts.baseline,HERE)
    rng=random.Random(opts.seed)
    cases=puzzles.copy()
    rng.shuffle(cases)
    method="batch-joint" if opts.batch_joint else "joint" if opts.joint else "frontier"
    out=opts.output or HERE/f"verified-{opts.backend}-{method}-{opts.seed}.csv"
    total=sum(map(len,best.values()))
    print(f"Start {opts.backend} with {total} instructions",flush=True)
    if opts.backend=="cuda":
        kernels=Kernels(witnesses=opts.witnesses)
        if opts.batch_joint:
            from gpu_patch_score import BatchScorer
            kernels.scorer=BatchScorer(opts.audit,opts.cpu_threshold)
    else:
        if opts.batch_joint:parser.error("--batch-joint requires the CUDA backend")
        from cpu_device import CPUKernels
        kernels=CPUKernels(opts.witnesses)
    start=time.perf_counter()
    compute=0
    hit_count=0
    saved=total
    parents=best.copy() if opts.parents_out else None
    if opts.export_proposals and not opts.batch_joint:parser.error("Proposal export requires --batch-joint")
    sink=opts.export_proposals.open("w",encoding="utf8") if opts.export_proposals else None
    for i,p in enumerate(cases[:opts.size],1):
        if total<=opts.target:break
        old=best[p.id]
        if sink:kernels.scorer.last_bank=[]
        result,seconds,hits=improve(p,old,kernels,opts,rng)
        if sink:
            import json
            sink.write(json.dumps([p.id,kernels.scorer.last_bank],separators=(",",":"))+"\n")
            if i%100==0:sink.flush()
        if parents is not None:parents[p.id]=result
        hit_count+=hits
        compute+=seconds
        if len(result)<len(old):
            total-=len(old)-len(result)
            best[p.id]=result
        if (i%10==0 or total<=opts.target) and total<saved:
            write_submission(out,puzzles,best)
            saved=total
        if i<=3 or i%25==0:
            print(f"{i} puzzles, score {total}, kernel {compute:.3f}s, wall {time.perf_counter()-start:.2f}s, feasible matches {hit_count}",flush=True)
    total=write_submission(out,puzzles,best)
    if sink:sink.close()
    if parents is not None:write_submission(opts.parents_out,puzzles,parents)
    print(f"Verified {total}, kernel {compute:.3f}s, wall {time.perf_counter()-start:.2f}s, feasible matches {hit_count}",flush=True)
    if opts.batch_joint:
        s=kernels.scorer
        print(f"Scored {s.singles} single rewrites and {s.groups} coupled rewrites; GPU scoring and result copy {s.gpu_seconds:.4f}s; reference checked {s.checked} in {s.cpu_seconds:.4f}s.",flush=True)
        if opts.audit:
            for lo,(batches,trials,cpu,gpu) in sorted(s.timing.items()):
                print(f"{lo}-{2*lo-1} trials per batch: {batches} batches, {trials} trials, native {cpu:.5f}s, CUDA {gpu:.5f}s")


if __name__=="__main__":
    main()
