"""Reproducible, validated arithmetic-graph search; no notebook execution."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv
import json
from pathlib import Path
import subprocess
import time
from core import Puzzle,validate_program,verify_submission,read_submission,encode

ROOT=Path(__file__).resolve().parent

def load():
    data=json.loads((ROOT/'inputs.json').read_text())
    puzzles=[Puzzle(x['id'],tuple(x['starting_values']),tuple(x['targets']),x['value_limit'],x['registers']) for x in data['puzzles']]
    return data,{p.id:p for p in puzzles}

def fingerprint(p,code):
    registers=list(p.starting_values)+[None]*(p.registers-len(p.starting_values))
    recipes={x:None for x in p.starting_values}
    for op,a,b,d in code:
        x,y=registers[a],registers[b]
        z=x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        registers[d]=z
        if op in ('+','*'):x,y=sorted((x,y))
        recipes.setdefault(z,(op,x,y))
    required=set();todo=list(p.targets)
    while todo:
        x=todo.pop()
        if x in required:continue
        required.add(x)
        if recipes[x]:todo.extend(recipes[x][1:])
    return frozenset((x,*recipes[x]) for x in required if recipes[x])

def choose_donors(data,p,champion,cap=4,gap=3):
    base=fingerprint(p,champion);seen={base};options=[]
    candidates=[(name,bank[p.id]) for name,bank in data['banks'].items()]
    candidates.extend(('historical_selected',c) for c in data['selected_donors'].get(p.id,[]))
    for name,c in candidates:
        if len(c)>len(champion)+gap:continue
        f=fingerprint(p,c)
        if f in seen:continue
        seen.add(f);options.append((name,c,f))
    covered=set(base);chosen=[]
    while options and len(chosen)<cap:
        pick=max(range(len(options)),key=lambda i:(len(options[i][2]-covered)/(1+max(0,len(options[i][1])-len(champion))),
                                                     -len(options[i][1]),options[i][0]))
        name,c,f=options.pop(pick)
        if not f-covered:continue
        chosen.append((name,c));covered.update(f)
    return chosen,len(covered-set(base))

def job(p,programs,rounds,seed,neighbors=0):
    lines=['1',f'{p.value_limit} {p.registers} {rounds} {neighbors} {seed%(2**32)}',
           ' '.join(map(str,[len(p.starting_values),*p.starting_values])),
           ' '.join(map(str,[len(p.targets),*sorted(p.targets)])),str(len(programs))]
    for c in programs:
        lines.append(str(len(c)));lines.extend(' '.join(map(str,op)) for op in c)
    return '\n'.join(lines)+'\n'

def run_one(executable,p,programs,rounds,seed,neighbors=0,timeout=300):
    for program in programs:validate_program(p,program)
    start=time.monotonic()
    result=subprocess.run([str(Path(executable).resolve())],input=job(p,programs,rounds,seed,neighbors),
                          text=True,capture_output=True,check=True,timeout=timeout)
    fields=result.stdout.split()
    if not fields or len(fields)!=1+4*int(fields[0]):raise ValueError('Malformed search output')
    candidate=[[fields[i],*map(int,fields[i+1:i+4])] for i in range(1,len(fields),4)]
    validate_program(p,candidate)
    best=min([*programs,candidate],key=len)
    plateaus=[];messages=[]
    for line in result.stderr.splitlines():
        if not line.startswith('ARCHIVE '):messages.append(line);continue
        fields=line.split()[1:]
        if not fields or len(fields)!=1+4*int(fields[0]):raise ValueError('Malformed plateau output')
        code=[[fields[i],*map(int,fields[i+1:i+4])] for i in range(1,len(fields),4)]
        validate_program(p,code)
        if len(code)<=len(best)+3:plateaus.append(code)
    return best,{'id':p.id,'before':len(programs[0]),'after':len(best),'rounds':rounds,
                 'seed':seed,'donors':len(programs)-1,'seconds':time.monotonic()-start,
                 'stderr':'\n'.join(messages)[-1000:],'plateaus':plateaus}

def save(path,puzzles,programs,details):
    path=Path(path);report=verify_submission(list(puzzles.values()),programs)
    temp=path.with_suffix('.tmp.csv')
    with temp.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['id','program'])
        for pid in sorted(puzzles):w.writerow([pid,encode(programs[pid])])
    verify_submission(list(puzzles.values()),read_submission(temp));temp.replace(path)
    report['details']=details
    path.with_suffix('.report.json').write_text(json.dumps(report,indent=2))
    return report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--executable',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--baseline');ap.add_argument('--rounds',type=int,default=100)
    ap.add_argument('--seed',type=int,default=20261121);ap.add_argument('--neighbors',type=int,default=0)
    ap.add_argument('--ids');ap.add_argument('--count',type=int,default=0)
    ap.add_argument('--workers',type=int,default=2);ap.add_argument('--reproduce',action='store_true')
    args=ap.parse_args();data,puzzles=load()
    programs=read_submission(args.baseline) if args.baseline else data['union'].copy()
    baseline=verify_submission(list(puzzles.values()),programs)['total_instructions'];start=time.monotonic()
    if args.reproduce:
        batch=data['manifest']['batches'][0];pid=batch['jobs'][0]['ids'][0]
        code,detail=run_one(args.executable,puzzles[pid],[programs[pid],*data['selected_donors'][pid]],
                            batch['rounds'],batch['seed']+int(pid[-4:]))
        programs[pid]=code;details=[detail]
    else:
        selections={pid:choose_donors(data,p,programs[pid]) for pid,p in puzzles.items()}
        if args.ids:ids=args.ids.split(',')
        else:
            # Fixed pre-search ranking: structural donor novelty, then program length.
            ids=sorted(puzzles,key=lambda pid:(-selections[pid][1],-len(programs[pid]),pid))
            if args.count:ids=ids[:args.count]
        details=[]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            fs={pool.submit(run_one,args.executable,puzzles[pid],
                            [programs[pid],*[c for _,c in selections[pid][0]]],args.rounds,
                            args.seed+int(pid[-4:]),args.neighbors):pid for pid in ids}
            for future in as_completed(fs):
                pid=fs[future]
                try:
                    code,detail=future.result();programs[pid]=code;details.append(detail)
                except (ValueError,subprocess.SubprocessError) as e:
                    details.append({'id':pid,'error':str(e)})
                if len(details)%10==0 or (details[-1].get('after',0)<details[-1].get('before',0)):
                    print(len(details),'/',len(ids),'saved',baseline-sum(map(len,programs.values())),
                          'elapsed',round(time.monotonic()-start,1),'last',{k:v for k,v in details[-1].items() if k!='plateaus'},flush=True)
    report=save(args.output,puzzles,programs,details)
    print({k:v for k,v in report.items() if k!='details'},'saved',baseline-report['total_instructions'],
          'seconds',round(time.monotonic()-start,1),flush=True)

