"""Pipeline GPU expression synthesis and CPU polishing, with a per-puzzle search budget."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
from types import SimpleNamespace

from gpu_frontier import Kernels,improve,merge,subgraphs
from private_core import graph_from_tape,load_programs,load_puzzles,replay,write_submission

HERE=Path(__file__).resolve().parent


def polish(executable,p,program,rounds,seed):
    lines=["1",f"{p.limit} {p.registers} {rounds} 0 {seed}",
           " ".join(map(str,[len(p.starts),*p.starts])),
           " ".join(map(str,[len(p.targets),*sorted(p.targets)])),"1",str(len(program))]
    lines.extend(" ".join(map(str,row)) for row in program)
    job=subprocess.run([str(executable)],input="\n".join(lines)+"\n",capture_output=True,text=True,check=True)
    tokens=job.stdout.split()
    if not tokens or len(tokens)!=1+4*int(tokens[0]):raise ValueError("Malformed native result")
    result=[[tokens[i],*map(int,tokens[i+1:i+4])] for i in range(1,len(tokens),4)]
    if replay(p,result)>len(program):raise ValueError("A native program degraded its seed")
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--puzzles",type=Path,default=Path(os.environ.get("ELF_PUZZLES","puzzles.csv")))
    ap.add_argument("--baseline",type=Path,default=Path("santa-2026-fast-search.csv"))
    ap.add_argument("--donor",action="append",type=Path,default=[])
    ap.add_argument("--seed",type=int,default=735121)
    ap.add_argument("--passes",type=int,default=3)
    ap.add_argument("--size",type=int,default=240)
    ap.add_argument("--min-length",type=int,default=0)
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--rounds",type=int,default=90)
    ap.add_argument("--target",type=int,default=131000)
    ap.add_argument("--priority",type=Path,help="Optional positive per-puzzle sampling weights.")
    ap.add_argument("--beam",type=int,default=0,help="Keep this many distinct equal-length arithmetic graphs per puzzle.")
    ap.add_argument("--witnesses",type=int,choices=(1,2,3,4),default=1)
    args=ap.parse_args()
    src=HERE/"incremental.cpp"
    version=hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    exe=HERE/(f"incremental-{version}"+(".exe" if os.name=="nt" else ""))
    if not exe.is_file():
        tmp=exe.with_name(f"{exe.stem}-{os.getpid()}"+exe.suffix)
        subprocess.run(["g++","-O3","-std=c++17",str(src),"-o",str(tmp)],check=True)
        if exe.is_file():tmp.unlink()
        else:tmp.replace(exe)
    ps=load_puzzles(args.puzzles)
    best=merge(ps,args.baseline,HERE)
    banks=[load_programs(path) for path in args.donor]
    for bank in banks:
        for p in ps:
            if len(bank[p.id])<len(best[p.id]):
                replay(p,bank[p.id]);best[p.id]=bank[p.id]
    total=sum(map(len,best.values()))
    output=HERE/f"verified-adaptive-{args.seed}.csv"
    # These compact preference counts persist across runs with the same seed.
    state_path=HERE/f"adaptive-state-{args.seed}.json"
    state=json.loads(state_path.read_text()) if state_path.is_file() else {}
    weights=json.loads(args.priority.read_text()) if args.priority else {}
    if args.beam<0 or any(not math.isfinite(w) or w<=0 for w in weights.values()):
        raise ValueError("Search weights must be positive and finite and beam width must be nonnegative.")
    alternatives={}
    def remember(p,program):
        if not args.beam or len(program)!=len(best[p.id]):return
        signature=frozenset(graph_from_tape(p,program))
        bucket=alternatives.setdefault(p.id,[])
        bucket[:]=[(s,t) for s,t in bucket if len(t)==len(program) and s!=signature]
        bucket.append((signature,program))
        if len(bucket)>args.beam:
            # Evict the graph with the smallest number of distinctive intermediate values.
            nearest=[min(len(s.symmetric_difference(u)) for j,(u,_) in enumerate(bucket) if i!=j)
                     for i,(s,_) in enumerate(bucket)]
            del bucket[min(range(len(bucket)),key=lambda i:nearest[i])]
    rng=random.Random(args.seed+sum(x[0] for x in state.values()))
    engine=Kernels(witnesses=args.witnesses)
    with ThreadPoolExecutor(args.workers) as pool:
        start=time.perf_counter()
        empty=0
        for epoch in range(args.passes):
            if total<=args.target:break
            eligible=[]
            for p in ps:
                key=p.id
                if len(best[key])<args.min_length or len(best[key])<=len(p.targets.difference(p.starts)):continue
                visits,saved=state.get(key,[0,0])
                # Favor cases where earlier search saved instructions while giving every case a chance.
                rate=(1+saved)/(2+visits)
                rate*=2.5 if 75<=len(best[key])<=165 else 1
                rate*=weights.get(key,1)
                rank=-math.log(max(1e-12,rng.random()))/rate
                eligible.append((rank,p))
            selected=[p for _,p in sorted(eligible,key=lambda v:v[0])[:args.size]]
            previous=total;last_saved=total
            gpu_saved=cpu_saved=neutral=0
            pending=[]
            def flush(block=False):
                nonlocal total,cpu_saved,pending
                left=[]
                for p,future in pending:
                    if not block and not future.done():
                        left.append((p,future));continue
                    program=future.result()
                    gain=len(best[p.id])-len(program)
                    if gain>0:
                        best[p.id]=program;total-=gain;cpu_saved+=gain;state[p.id][1]+=gain
                pending=left
            for i,p in enumerate(selected,1):
                key=p.id
                visits,saved=state.setdefault(key,[0,0])
                state[key][0]+=1
                options=[best[key]]
                options.extend(t for _,t in alternatives.get(key,()) if len(t)==len(best[key]))
                for bank in banks:
                    if len(bank[key])==len(best[key]) and bank[key]!=best[key]:options.append(bank[key])
                seed_tape=rng.choice(options)
                dictionary=rng.choice(("all","all","all","shared","prefix"))
                opts=SimpleNamespace(width=rng.choice((9,11,13)),anchors=rng.choice((16,24,32)),
                    outer=rng.choice((5,9,13)),hits=8,shard=24,wide=True,min_cut=4,rhs=dictionary,
                    neutral=3,joint=False,batch_joint=False)
                program,_,_=improve(p,seed_tape,engine,opts,rng)
                gain=len(best[key])-len(program)
                if gain>0:
                    best[key]=program;state[key][1]+=gain;gpu_saved+=gain;total-=gain
                different=program!=seed_tape
                if different and not gain:neutral+=1
                if different:remember(p,program)
                # Spending more CPU time on a new expression graph pays for a fresh pass.
                rounds=args.rounds if different else max(12,args.rounds//3)
                pending.append((p,pool.submit(polish,exe.resolve(),p,program,rounds,rng.randrange(2**30))))
                flush()
                if len(pending)>=3*args.workers:pending[0][1].result();flush()
                if i%50==0:
                    if total<last_saved:
                        write_submission(output,ps,best);last_saved=total
                    print(f"Pass {epoch+1}, {i}/{len(selected)}, {total} instructions, GPU {gpu_saved}, CPU {cpu_saved}, alternative parents {neutral}, {time.perf_counter()-start:.1f}s",flush=True)
                if total<=args.target:break
            flush(True)
            write_submission(output,ps,best)
            scratch=state_path.with_suffix(".tmp")
            scratch.write_text(json.dumps(state),encoding="utf8");scratch.replace(state_path)
            print(f"Verified pass {epoch+1}: {previous} to {total}, GPU {gpu_saved}, CPU {cpu_saved}, alternative parents {neutral}.",flush=True)
            empty=empty+1 if previous==total else 0
            if empty>=2:break


if __name__=="__main__":
    main()
