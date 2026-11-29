"""Evaluate cross-target rewrites in parallel, including shared nodes and cycles."""
from collections import Counter,defaultdict
from itertools import combinations
import random
import numpy as np
import torch
import ctypes
import os
from pathlib import Path
import subprocess
import time
from private_core import (allocate,graph_from_tape,pressure_allocate,repair_schedule,
                          replay,topological_order)
from torch_device import Kernels


class BatchScorer:
    def __init__(self,audit=False,cpu_threshold=0):
        self.kernel=Kernels("patch_score.cu",("patch_score",))
        self.checked=self.singles=self.groups=0
        self.gpu_seconds=self.cpu_seconds=0.
        self.reference=None
        self.audit=audit
        self.cpu_threshold=cpu_threshold
        self.timing=defaultdict(lambda:[0,0,0.,0.])
        if audit or cpu_threshold:
            folder=Path(__file__).resolve().parent
            cpp=folder/"patch_ref.cpp"
            lib=cpp.with_suffix(".dll" if os.name=="nt" else ".so")
            if not lib.is_file() or lib.stat().st_mtime<max(cpp.stat().st_mtime,(folder/"patch_score.cu").stat().st_mtime):
                subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",str(cpp),"-o",str(lib)],check=True)
            self.library=ctypes.CDLL(str(lib))
            self.reference=self.library.reference_score
            self.reference.restype=None

    def optimize(self,p,tape,original,proposals,rng,pair_budget):
        if not proposals:return tape
        self.last_bank=[(target,[(v,*rec) for v,rec in patch.items()]) for target,patch in proposals]
        ids=dict.fromkeys(p.starts)
        ids.update(dict.fromkeys(original))
        ids={v:i for i,v in enumerate(ids)}
        first=len(set(p.starts));n=len(ids)
        if n+32>1024:return tape
        aa=[0]*n;bb=[0]*n
        for v,(_,a,b) in original.items():aa[ids[v]],bb[ids[v]]=ids[a],ids[b]
        uses=Counter(x for _,a,b in original.values() for x in (a,b));uses.update(p.targets)
        packed=[]
        offsets=[0]
        features=[]
        for root,fix in proposals:
            for v in fix:ids.setdefault(v,len(ids))
            changed=set(fix)
            new=changed-original.keys()
            now={x for _,a,b in fix.values() for x in (a,b)}
            lower=set()
            def released(v,depth):
                if v in lower or v not in original or v in now:return
                lower.add(v)
                if depth and uses[v]<=1:
                    _,a,b=original[v];released(a,depth-1);released(b,depth-1)
            for v in changed & original.keys():
                _,a,b=original[v];released(a,3);released(b,3)
            features.append([(1,x) for x in new]+[(0,x) for x in lower])
            for v,(_,a,b) in fix.items():packed.extend((ids[v],ids[a],ids[b]))
            offsets.append(len(packed)//3)
        def tensor(a):return torch.as_tensor(a,dtype=torch.int32,device="cuda")
        roots=sorted(ids[v] for v in p.targets)
        host=[np.asarray(x,dtype=np.int32) if isinstance(x,list) else x for x in (aa,bb,first,n,roots,len(roots),packed,offsets)]
        parameters=[tensor(a) if isinstance(a,np.ndarray) else a for a in host]
        def query(combos):
            if not combos:return np.empty(0,dtype=np.int32)
            cases=np.full((len(combos),4),-1,dtype=np.int32)
            for row,choice in zip(cases,combos):row[:len(choice)]=choice
            expected=None
            if self.reference and (self.audit or len(combos)<=self.cpu_threshold):
                expected=np.empty(len(combos),np.int32)
                args=[ctypes.c_void_p(x.ctypes.data) if isinstance(x,np.ndarray) else x for x in [*host,cases,len(combos),expected]]
                tick=time.perf_counter()
                self.reference(*args)
                cpu_time=time.perf_counter()-tick
                self.cpu_seconds+=cpu_time
                if not self.audit:return expected
            out=torch.empty(len(combos),dtype=torch.int32,device="cuda")
            inputs=[*parameters,tensor(cases),len(combos),out]
            if self.audit:self.kernel.sync()
            start=time.perf_counter()
            self.kernel.launch("patch_score",(len(combos)+127)//128,1,inputs)
            values=out.cpu().numpy()
            gpu_time=time.perf_counter()-start
            self.gpu_seconds+=gpu_time
            if self.audit:
                if not np.array_equal(values,expected):raise RuntimeError("CPU/GPU sparse scores disagree")
                self.checked+=len(combos)
                lo=1<<(len(combos).bit_length()-1)
                group=self.timing[lo];group[0]+=1;group[1]+=len(combos);group[2]+=cpu_time;group[3]+=gpu_time
            return values
        singles=[(i,) for i in range(len(proposals))]
        single_scores=query(singles)
        self.singles+=len(singles)
        legal=[i for i,x in enumerate(single_scores) if x<=len(tape)+2]
        groups=defaultdict(list)
        for i in legal:
            for key in features[i]:groups[key].append(i)
        ranked_groups=list(groups.values());rng.shuffle(ranked_groups)
        pairs=set()
        for group in ranked_groups:
            if len(group)<2:continue
            rng.shuffle(group)
            group.sort(key=lambda i:single_scores[i])
            per_root=defaultdict(list)
            for i in group:
                arr=per_root[proposals[i][0]]
                if len(arr)<6:arr.append(i)
            options=list(per_root.values())
            for a,b in combinations(options,2):
                for i in a:
                    for j in b:pairs.add(tuple(sorted((i,j))))
            if len(options)>=3:
                for _ in range(min(100,len(options)*9)):
                    items=rng.sample(options,min(len(options),rng.choice((3,3,4))))
                    pairs.add(tuple(sorted(rng.choice(v) for v in items)))
            if len(pairs)>=3*pair_budget:break
        combos=list(pairs)
        if len(combos)>pair_budget:combos=rng.sample(combos,pair_budget)
        scores=query(combos)
        self.groups+=len(combos)
        wins=[(int(x),c) for x,c in zip(single_scores,singles) if x<len(tape)]
        wins.extend((int(x),c) for x,c in zip(scores,combos) if x<len(tape))
        best=tape
        champion=original
        for value,indices in sorted(wins)[:200]:
            trial=champion.copy()
            for i in indices:trial.update(proposals[i][1])
            order=topological_order(trial,p.starts,p.targets)
            if champion is original and (order is None or len(order)!=value):
                raise RuntimeError("The sparse CUDA rewrite score failed independent verification.")
            if order is None or len(order)>=len(best):continue
            candidate=repair_schedule(p,trial,original)
            if candidate is None:candidate=allocate(trial,p.starts,p.targets,p.registers)
            if candidate is None:candidate=pressure_allocate(p,trial)
            if candidate is not None and len(candidate)<len(best):
                replay(p,candidate);best=candidate;champion=graph_from_tape(p,best)
        return best
