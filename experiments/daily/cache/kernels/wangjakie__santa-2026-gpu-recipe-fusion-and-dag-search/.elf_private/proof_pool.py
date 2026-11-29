"""Extract a short, executable circuit from GPU rewrites and verified parent programs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import os
from pathlib import Path
import random
import time

from ortools.sat.python import cp_model
from private_core import (allocate,graph_from_tape,load_programs,load_puzzles,
                          schedule_rewrite,replay,write_submission)

HERE=Path(__file__).resolve().parent


def components(network):
    """Tarjan components restrict ordering variables to genuinely cyclic alternatives."""
    labels={}; low={}; stack=[]; active=set(); comp={}; sizes=[]
    def visit(v):
        labels[v]=low[v]=len(labels)
        stack.append(v);active.add(v)
        for x in network[v]:
            if x not in labels:
                visit(x);low[v]=min(low[v],low[x])
            elif x in active:low[v]=min(low[v],labels[x])
        if low[v]==labels[v]:
            n=0
            while True:
                x=stack.pop();active.remove(x);comp[x]=len(sizes);n+=1
                if x==v:break
            sizes.append(n)
    for v in network:
        if v not in labels:visit(v)
    return comp,sizes


def one(job):
    p,source,other,patches,seconds,seed=job
    initial=set(p.starts)
    ref=graph_from_tape(p,source)
    if len(source)<=len(p.targets-initial):return p.id,source
    recipes={}
    def record(v,op,a,b):
        if v in initial or v==a or v==b:return
        if op in "+*" and a>b:a,b=b,a
        recipes.setdefault(v,set()).add((op,a,b))
    for tape in [source,*other]:
        for v,r in graph_from_tape(p,tape).items():record(v,*r)
    for _,patch in patches:
        for v,op,a,b in patch:record(v,op,a,b)
    # Propagate which values can actually be formed, before modeling optional producers.
    possible=initial.copy()
    while True:
        last=len(possible)
        for v,options in recipes.items():
            if v not in possible and any(a in possible and b in possible for _,a,b in options):possible.add(v)
        if len(possible)==last:break
    useful=set(p.targets-initial)
    queue=list(useful)
    while queue:
        v=queue.pop()
        options={r for r in recipes[v] if r[1] in possible and r[2] in possible}
        recipes[v]=options
        for _,a,b in options:
            for x in (a,b):
                if x not in initial and x not in useful:useful.add(x);queue.append(x)
    if all(len(recipes[v])==1 for v in useful):return p.id,source
    network={v:{x for _,a,b in recipes[v] for x in (a,b) if x in useful} for v in useful}
    comp,sizes=components(network)
    model=cp_model.CpModel()
    on={v:model.new_bool_var("") for v in useful}
    for v in p.targets-initial:model.add(on[v]==1)
    order={v:model.new_int_var(0,sizes[comp[v]]-1,"") for v in useful if sizes[comp[v]]>1}
    for v in useful:
        choices=[]
        for _,a,b in sorted(recipes[v]):
            args={a,b}-initial
            if not args:
                choices=None;break
            internal=[x for x in args if comp[x]==comp[v]]
            if len(args)==1 and not internal:
                choices.append(on[next(iter(args))]);continue
            if len(recipes[v])==1:
                gate=on[v]
            else:
                gate=model.new_bool_var("")
            for x in args:model.add_implication(gate,on[x])
            for x in internal:model.add(order[v]>order[x]).only_enforce_if(gate)
            choices.append(gate)
        if choices is not None:model.add_bool_or([~on[v],*choices])
    objective=sum(on.values())
    model.add(objective<len(source));model.minimize(objective)
    for v,x in on.items():model.add_hint(x,int(v in ref))
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.max_time_in_seconds=seconds
    solver.parameters.random_seed=seed
    status=solver.solve(model)
    if status not in (cp_model.FEASIBLE,cp_model.OPTIMAL):return p.id,source
    selected={v for v,x in on.items() if solver.value(x)}
    best=source
    rng=random.Random(seed)
    available=list(selected)
    for trial in range(4):
        if trial:rng.shuffle(available)
        made=initial.copy();g={}
        while True:
            before=len(made)
            for v in available:
                if v in made:continue
                for r in sorted(recipes[v],key=lambda r:r not in (ref.get(v),)):
                    if r[1] in made and r[2] in made:
                        g[v]=r;made.add(v);break
            if p.targets<=made:break
            if len(made)==before:raise RuntimeError("A supposedly acyclic certificate could not be evaluated.")
        candidate=schedule_rewrite(p,g,ref)
        if candidate is not None and len(candidate)<len(best):
            replay(p,candidate);best=candidate
        if len(best)<=solver.objective_value:break
    return p.id,best


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--puzzles",type=Path,default=Path(os.environ.get("ELF_PUZZLES","puzzles.csv")))
    ap.add_argument("--baseline",type=Path,default=Path("santa-2026-fast-search.csv"))
    ap.add_argument("--donor",type=Path,action="append",default=[])
    ap.add_argument("--rules",type=Path,action="append",default=[])
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--seconds",type=float,default=1.0)
    ap.add_argument("--size",type=int,default=1000)
    ap.add_argument("--seed",type=int,default=41631)
    ap.add_argument("--target",type=int,default=131000)
    args=ap.parse_args()
    ps=load_puzzles(args.puzzles)
    donors=[load_programs(f) for f in args.donor]
    best=load_programs(args.baseline)
    for f in HERE.glob("verified-*.csv"):
        bank=load_programs(f)
        for p in ps:
            if len(bank[p.id])<len(best[p.id]):
                replay(p,bank[p.id]);best[p.id]=bank[p.id]
    patches={}
    for f in args.rules:
        for row in f.read_text().splitlines():
            key,fixes=json.loads(row)
            patches.setdefault(key,[]).extend(fixes)
    rng=random.Random(args.seed)
    cases=ps.copy();rng.shuffle(cases)
    jobs=[]
    for p in cases[:args.size]:
        distinct=[]
        for bank in donors:
            t=bank[p.id]
            if t!=best[p.id] and len(t)<=len(best[p.id])+24 and t not in distinct:distinct.append(t)
        jobs.append((p,best[p.id],distinct,patches.get(p.id,()),args.seconds,rng.randrange(2**30)))
    out=HERE/f"verified-proof-pool-{args.seed}.csv"
    init=sum(map(len,best.values()));gain=0;saved=0;start=time.monotonic()
    print("Starting source-aware proof extraction at",init,flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures=[pool.submit(one,job) for job in jobs] if init>args.target else []
        for i,f in enumerate(as_completed(futures),1):
            key,program=f.result()
            gain+=len(best[key])-len(program);best[key]=program
            if i%100==0 or init-gain<=args.target:
                if gain>saved:write_submission(out,ps,best);saved=gain
                print(f"{i} circuits, {init-gain} instructions, {gain} saved, {time.monotonic()-start:.1f}s",flush=True)
            if init-gain<=args.target:
                for job in futures:job.cancel()
                break
    print("Verified",write_submission(out,ps,best),flush=True)

if __name__=="__main__":
    main()
