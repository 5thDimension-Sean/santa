"""Four-operation plateau bridges followed by the existing graph polisher."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import subprocess
import time
from core import validate_program
from deep3 import queries
from optimize import reachable, compile_graph
from experiment import load, fingerprint, choose_donors, run_one, save


def neighbors(p, code, executable, seed=0, cap=12, timeout=60):
    values, recipes, roots, qs = queries(p, code, 4)
    if not qs: return []
    rng = random.Random(seed); rng.shuffle(qs)
    data = [f'{len(values)} {len(qs)} {p.value_limit}', ' '.join(map(str, values))]
    for n, allowed in qs: data.append(' '.join(map(str, [n, len(allowed)] + allowed)))
    process = subprocess.run([str(Path(executable).resolve())], input='\n'.join(data)+'\n',
                             text=True, capture_output=True, check=True, timeout=timeout)
    lines = iter(process.stdout.splitlines()); candidates = []; seen = {fingerprint(p, code)}
    for n, allowed in qs:
        got, count = map(int, next(lines).split())
        if n != got: raise ValueError('Query response mismatch')
        for _ in range(count):
            fields = next(lines).split()
            if len(fields) not in (9, 12): raise ValueError('Expression response mismatch')
            expr = [(fields[i], int(fields[i+1]), int(fields[i+2])) for i in range(0, len(fields), 3)]
            trial = recipes + expr[:-1]; trial[n] = expr[-1]
            cost = sum(a >= len(p.starting_values) for a in reachable(trial, roots))
            if cost > len(code): continue
            for priority in ('original', 'demand', 'release'):
                compiled = compile_graph(p, trial, roots, priority)
                if compiled is None: continue
                key = fingerprint(p, compiled)
                if key not in seen:
                    seen.add(key); candidates.append(compiled)
                break
    if next(lines, None) is not None: raise ValueError('Extra synthesis output')
    base = fingerprint(p, code)
    candidates.sort(key=lambda c: (len(c), -len(fingerprint(p, c)-base)))
    selected = []; covered = set(base)
    while candidates and len(selected) < cap:
        i = max(range(len(candidates)), key=lambda j: (len(fingerprint(p, candidates[j])-covered), -len(candidates[j])))
        candidate = candidates.pop(i); selected.append(candidate); covered.update(fingerprint(p, candidate))
    return selected


def improve(p, code, synth, polisher, seed, rounds=160, donors=()):
    began = time.monotonic()
    generated = neighbors(p, code, synth, seed, cap=8)
    best = min([code, *generated], key=len)
    info = {'id': p.id, 'before': len(code), 'bridge_candidates': len(generated), 'searches': []}
    for offset in range(0, len(generated), 4):
        group = generated[offset:offset+4]
        # Keep four genuinely new bridges rather than duplicate public donors.
        result, detail = run_one(polisher, p, [best, *group], rounds, seed+offset, 0, timeout=90)
        if len(result) < len(best): best = result
        info['searches'].append({k: v for k, v in detail.items() if k != 'plateaus'})
    info.update(after=len(best), seconds=time.monotonic()-began)
    validate_program(p, best)
    return best, info


