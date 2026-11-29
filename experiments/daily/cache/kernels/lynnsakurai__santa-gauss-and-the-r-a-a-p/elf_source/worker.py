"""One isolated, killable search job. Receives JSON; returns JSON."""
import json
from pathlib import Path
import sys
import subprocess
import time
from core import Puzzle, validate_program
from experiment import run_one
from bridge import neighbors


def work(request):
    p = Puzzle(**{**request['puzzle'], 'starting_values': tuple(request['puzzle']['starting_values']),
                  'targets': tuple(request['puzzle']['targets'])})
    best = request['program']; validate_program(p, best)
    donors = request.get('donors', [])
    for code in donors: validate_program(p, code)
    seed = request['seed']; rounds = request['rounds']; kind = request['kind']
    began = time.monotonic(); deadline = began + request.get('seconds', 90)
    details = []; plateaus = []; generated = []; timed_out = False
    def left(): return max(.1, deadline-time.monotonic())
    if kind=='scaffold':
        from scaffold import improve
        try:
            best,info=improve(p,best,request['scaffold'],seconds=min(12,left()),extent=24,cap=24)
            details.append(info);timed_out=info['timed_out']
        except subprocess.TimeoutExpired:timed_out=True
    elif kind in ('factor', 'residue'):
        from factor_search import search
        best, info = search(p,best,request[kind],offset_width=128 if kind=='factor' else 192,
                            passes=2,seconds=left(),min_cone=6 if kind=='factor' else 5)
        details.append(info);timed_out=info['timed_out']
    elif kind == 'joint':
        from joint_search import search
        best, info = search(p, [best, *donors], left(), helpers=64, seed=seed,
                            ordered=True, structural=True)
        details.append(info)
    else:
        if kind == 'bridge':
            try:
                generated = neighbors(p, best, request['synth'], seed, cap=8, timeout=left())
            except subprocess.TimeoutExpired:
                timed_out = True
            best = min([best, *generated], key=len)
            groups = [generated[i:i+4] for i in range(0, len(generated), 4)]
        elif kind == 'graph': groups = [donors[:4]]
        else: raise ValueError('Unknown search kind')
        for i, group in enumerate(groups):
            if time.monotonic() >= deadline:
                timed_out = True
                break
            try:
                candidate, info = run_one(request['polisher'], p, [best, *group], rounds, seed+i*7919,
                                          neighbors=8, timeout=left())
            except subprocess.TimeoutExpired:
                timed_out = True
                break
            if len(candidate) < len(best): best = candidate
            plateaus.extend(info.pop('plateaus', [])); details.append(info)
    validate_program(p, best)
    return {'program': best, 'plateaus': generated+plateaus,
            'details': details, 'seconds': time.monotonic()-began, 'timed_out': timed_out}

if __name__ == '__main__':
    print(json.dumps(work(json.load(sys.stdin)), separators=(',', ':')))
