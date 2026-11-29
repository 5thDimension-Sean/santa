"""Non-regressing search, state-aware resume, and atomic verified exports."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import csv
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from core import Puzzle, validate_program, verify_submission, read_submission, encode
from experiment import fingerprint


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def select(p, best, candidates, cap=8):
    base = fingerprint(p, best); seen = {base}; covered = set(base); options = []
    for code in candidates:
        validate_program(p, code)
        # A longer complete program can still donate a cheaper shared subgraph.
        # Its extra instructions reduce its priority; they are never exported.
        if len(code) > len(best)+32: continue
        key = fingerprint(p, code)
        if key not in seen: seen.add(key); options.append((code, key))
    chosen = []
    while options and len(chosen) < cap:
        j = max(range(len(options)), key=lambda i: (len(options[i][1]-covered)/(1+max(0,len(options[i][0])-len(best))), -len(options[i][0])))
        code, key = options.pop(j)
        if not key-covered: continue
        chosen.append(code); covered.update(key)
    return chosen


def export(out, puzzles, best, provenance):
    result = verify_submission(list(puzzles.values()), best)
    temporary = out/'submission.tmp.csv'
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        w = csv.writer(stream); w.writerow(['id', 'program'])
        for pid in sorted(best): w.writerow([pid, encode(best[pid])])
    verify_submission(list(puzzles.values()), read_submission(temporary))
    temporary.replace(out/'submission.csv')
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2))
    return result


def isolated(request, source, timeout):
    command = [sys.executable, str(source/'worker.py')]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(json.dumps(request), timeout=timeout)
    except subprocess.TimeoutExpired:
        # Terminate the complete isolated job, including a running C++ child.
        try: os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        process.communicate()
        raise
    if process.returncode: raise subprocess.CalledProcessError(process.returncode,command,stdout,stderr)
    return json.loads(stdout)


def run(payload, out, source, mode='verify', budget=1800, rounds=240, workers=2,
        epochs=2, seed=20261123, extra_csvs=(), enable_joint=False):
    if mode not in ('verify', 'search'): raise ValueError('MODE must be verify or search')
    if budget <= 0 or rounds < 1 or not 1 <= workers <= 4 or epochs < 1: raise ValueError('Invalid budget')
    out = Path(out).resolve(); source = Path(source).resolve(); out.mkdir(parents=True, exist_ok=True)
    puzzles = {x['id']: Puzzle(x['id'], tuple(x['starting_values']), tuple(x['targets']), x['value_limit'], x['registers']) for x in payload['puzzles']}
    best = dict(payload['programs']); starting = verify_submission(list(puzzles.values()), best)['total_instructions']
    provenance = dict(payload['provenance'])
    donors = {pid: select(p, best[pid], payload['donors'].get(pid, [])) for pid, p in puzzles.items()}
    dataset = digest([asdict(puzzles[k]) for k in sorted(puzzles)])
    engine = digest({str(p.relative_to(source)): p.read_text() for p in sorted(source.rglob('*')) if p.suffix in ('.py','.cpp','.inc')})
    done = set(); checkpoint = out/'frontier_checkpoint.json.gz'; events = []; errors = []; timeouts = []
    def merge(pid, code, origin):
        if pid not in puzzles: raise ValueError('Unknown puzzle: '+pid)
        validate_program(puzzles[pid], code)
        if len(code) < len(best[pid]):
            donors[pid].append(best[pid]); best[pid] = code; provenance[pid] = origin
            return True
        return False
    if checkpoint.exists():
        state = json.loads(gzip.decompress(checkpoint.read_bytes()))
        if state['dataset'] != dataset: raise ValueError('Checkpoint dataset differs')
        for pid, code in state['programs'].items(): merge(pid, code, state.get('provenance', {}).get(pid, 'validated checkpoint'))
        for pid, codes in state.get('donors', {}).items():
            if pid not in puzzles: raise ValueError('Unknown checkpoint ID')
            donors[pid] = select(puzzles[pid], best[pid], donors[pid]+codes)
        if state.get('engine') == engine: done.update(state.get('done', []))
    # Recover a verified export even if the kernel stopped between the atomic
    # CSV replacement and checkpoint replacement. Validate the whole file first.
    previous_export=out/'submission.csv'
    if previous_export.exists():
        recovered=read_submission(previous_export)
        verify_submission(list(puzzles.values()),recovered)
        for pid,code in recovered.items():
            if merge(pid,code,'recovered validated export'):done.clear()
    for path in extra_csvs:
        # Parse and validate the entire candidate file before merging any row.
        bank = read_submission(path)
        for pid, code in bank.items():
            if pid not in puzzles: raise ValueError('Unknown external ID: '+pid)
            validate_program(puzzles[pid], code)
        for pid, code in bank.items():
            merge(pid, code, 'validated extra CSV: '+str(path)); donors[pid].append(code)
    donors = {pid: select(puzzles[pid], best[pid], codes) for pid, codes in donors.items()}
    def persist():
        state = {'dataset': dataset, 'engine': engine, 'programs': best, 'donors': donors,
                 'provenance': provenance, 'done': sorted(done)}
        temp = checkpoint.with_suffix('.tmp')
        temp.write_bytes(gzip.compress(json.dumps(state, separators=(',', ':')).encode(), mtime=0)); temp.replace(checkpoint)
    # A valid submission is created BEFORE compiling or starting optional search.
    export(out, puzzles, best, provenance); persist()
    print('Initial verified export:', sum(map(len,best.values())), flush=True)
    began = time.monotonic(); deadline = began+budget; compiler_info = None; binaries = {}
    if mode == 'search':
        compiler = shutil.which('g++') or shutil.which('c++')
        if compiler:
            compiler_info = subprocess.run([compiler, '--version'], text=True, capture_output=True, check=True).stdout.splitlines()[0]
            for name, cpp, flags in [('graph', 'adaptive.cpp', []), ('bridge', 'search3.cpp', ['-DSEARCH_FOUR', '-DFULL_FACTOR_DICTIONARY']),
                                     ('factor','factor_cone.cpp',[]),('residue','residue_cone.cpp',[]),
                                     ('scaffold','shared_factors.cpp',[])]:
                binary = out/('elf_'+name)
                try:
                    subprocess.run([compiler, '-O3', '-std=c++17', *flags, '-I', str(source/'upstream'), str(source/cpp), '-o', str(binary)],
                                   capture_output=True, text=True, check=True, timeout=max(.1,min(60,deadline-time.monotonic())))
                    binaries[name] = str(binary)
                except (OSError, subprocess.SubprocessError) as e: errors.append({'stage': 'compile '+name, 'error': str(e)[:300]})
        else: errors.append({'stage': 'compile', 'error': 'C++17 compiler unavailable; verified export retained'})
        if 'graph' in binaries and time.monotonic() < deadline:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for epoch in range(epochs):
                    # Favor useful differences per unit of program size, not only the largest graphs.
                    ranking = sorted(puzzles, key=lambda pid: (-sum(len(fingerprint(puzzles[pid],c)-fingerprint(puzzles[pid],best[pid])) for c in donors[pid])/max(1,len(best[pid])), pid))
                    todo = iter(ranking); pending = {}; exhausted = False
                    while pending or not exhausted:
                        while len(pending) < workers and not exhausted and time.monotonic() < deadline:
                            pid = next(todo, None)
                            if pid is None: exhausted=True; break
                            if len(best[pid]) == len(set(puzzles[pid].targets)-set(puzzles[pid].starting_values)): continue
                            arms=[name for name in ('scaffold','factor','residue','bridge','graph') if name in binaries]
                            kind=arms[(int(pid[-4:])+epoch)%len(arms)]
                            if enable_joint and epoch%3 == 2: kind = 'joint'
                            task_seed = (seed+int(pid[-4:])+104729*epoch)%(2**32)
                            chosen = select(puzzles[pid], best[pid], donors[pid], cap=4)
                            # Input-state identity avoids stale "done" records after a better
                            # incumbent or newly discovered donor is imported.
                            signature = digest({'best': best[pid], 'donors': chosen})
                            key = f'{pid}:{kind}:{rounds}:{task_seed}:{signature}'
                            if key in done: continue
                            seconds = max(.1,min(90,deadline-time.monotonic()))
                            request = {'puzzle': asdict(puzzles[pid]), 'program': best[pid], 'donors': chosen,
                                       'kind': kind, 'seed': task_seed, 'rounds': rounds, 'seconds': max(.1, seconds-.1),
                                       'polisher': binaries['graph'], 'synth': binaries.get('bridge'),
                                       'factor':binaries.get('factor'),'residue':binaries.get('residue'),
                                       'scaffold':binaries.get('scaffold')}
                            future = pool.submit(isolated, request, source, seconds)
                            pending[future] = (pid, kind, key)
                        if time.monotonic() >= deadline: exhausted = True
                        if not pending: break
                        ready, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                        for future in ready:
                            pid, kind, key = pending.pop(future)
                            try:
                                result = future.result(); before=len(best[pid])
                                gained = merge(pid, result['program'], 'validated '+kind+' search')
                                donors[pid] = select(puzzles[pid],best[pid],donors[pid]+result['plateaus'])
                                if result.get('timed_out'): timeouts.append({'id':pid,'kind':kind})
                                else: done.add(key)
                                events.append({'id':pid,'kind':kind,'before':before,'after':len(best[pid]),'seconds':result['seconds'],'timed_out':result.get('timed_out',False),'details':result['details']})
                                if gained:
                                    export(out,puzzles,best,provenance);persist()
                                    print('Improved',pid,before,'->',len(best[pid]),'score',sum(map(len,best.values())),flush=True)
                            except subprocess.TimeoutExpired: timeouts.append({'id':pid,'kind':kind})
                            except (ValueError,OSError,subprocess.SubprocessError) as e:
                                errors.append({'id':pid,'kind':kind,'error':str(e)[:400], 'stderr':(getattr(e,'stderr','') or '')[-1200:]})
                            if len(events) and len(events)%20 == 0:
                                persist();print('Jobs:',len(events),'score:',sum(map(len,best.values())),flush=True)
                    if time.monotonic() >= deadline: break
    persist(); report=export(out,puzzles,best,provenance)
    if report['total_instructions'] > starting: raise RuntimeError('Program selection regressed')
    report.update(embedded_score=starting, saved_vs_embedded=starting-report['total_instructions'],
                  supplied_score=payload['baseline_report']['total_instructions'], mode=mode,
                  saved_vs_supplied=payload['baseline_report']['total_instructions']-report['total_instructions'],
                  completed_jobs=len(events), errors=errors, budget_timeouts=timeouts,
                  seconds=round(time.monotonic()-began,3),compiler=compiler_info,uploaded_to_kaggle=False)
    (out/'validation_report.json').write_text(json.dumps(report,indent=2))
    (out/'search_log.json').write_text(json.dumps(events,indent=2))
    print(json.dumps(report,indent=2));return report
