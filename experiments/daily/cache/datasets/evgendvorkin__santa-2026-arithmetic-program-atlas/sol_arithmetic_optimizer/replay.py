import json as atlas_json
from collections import Counter as AtlasCounter
def atlas_require(condition, message):
    if not condition:
        raise ValueError(message)

def atlas_replay(puzzle, program, trace=False):
    pid = puzzle['id']; n = int(puzzle['registers']); cap = int(puzzle['value_limit'])
    starts = atlas_json.loads(puzzle['starting_values']); targets = set(atlas_json.loads(puzzle['targets']))
    atlas_require(n == 48 and len(starts) <= n, f'{pid}: invalid register configuration')
    atlas_require(isinstance(program, list) and len(program) <= 4096, f'{pid}: invalid program length')
    regs = starts + [None]*(n-len(starts)); seen = set(starts); counts = AtlasCounter()
    writers = [-i-1 if i < len(starts) else None for i in range(n)]
    last_read = {}; steps = []; coverage = [len(targets & seen)]; produced = []
    for t, ins in enumerate(program):
        where = f'{pid}, instruction {t+1}'
        atlas_require(isinstance(ins,list) and len(ins)==4, where+': invalid instruction')
        op,a,b,d = ins
        atlas_require(all(type(k) is int and 0 <= k < n for k in (a,b,d)), where+': invalid register')
        x,y = regs[a],regs[b]
        atlas_require(x is not None and y is not None, where+': undefined operand')
        if op == '+': v=x+y
        elif op == '-': v=x-y
        elif op == '*': v=x*y
        elif op == '/':
            atlas_require(y != 0 and x % y == 0, where+': non-exact division'); v=x//y
        else: raise ValueError(where+': unknown operator')
        atlas_require(1 <= v <= cap, where+': value outside [1, value_limit]')
        parents=(writers[a],writers[b])
        for parent in set(parents): last_read[parent]=t
        new_target = v in targets and v not in seen
        if trace: steps.append(dict(step=t+1,x=x,y=y,op=op,value=v,parents=parents,target=new_target))
        regs[d]=v; writers[d]=t; seen.add(v); produced.append(v); counts[op]+=1
        coverage.append(len(targets & seen))
    atlas_require(targets <= seen, f'{pid}: {len(targets-seen)} targets missing')
    # SSA liveness counts future reads, not merely the number of initialized registers.
    writers = [-i-1 if i < len(starts) else None for i in range(n)]
    live=[sum(w is not None and last_read.get(w,-1)>=0 for w in writers)]
    for t, ins in enumerate(program):
        writers[ins[3]]=t
        live.append(sum(w is not None and last_read.get(w,-1)>t for w in writers))
    return dict(steps=len(program),targets=len(targets),counts=counts,peak_live=max(live),coverage=coverage,
                live=live,trace=steps,unique_values=len(set(produced)))

