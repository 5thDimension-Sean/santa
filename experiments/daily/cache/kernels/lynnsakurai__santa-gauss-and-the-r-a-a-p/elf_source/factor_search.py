"""Compile bounded factor proposals into valid 48-register programs."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import subprocess
import time
from core import validate_program,read_submission
from experiment import load,save
from deep3 import queries
from optimize import reachable,compile_graph


def materialize(p,values,recipes,roots,n,allowed,expr):
    # Reuse equal new intermediates instead of paying twice for equal factors.
    known={values[a]:a for a in allowed};translated={a:a for a in allowed}
    trial=recipes.copy();nums=values.copy();last=None
    for i,(op,a,b) in enumerate(expr):
        if a not in translated or b not in translated:raise ValueError('Unsafe expression source')
        a,b=translated[a],translated[b];x,y=nums[a],nums[b]
        if op=='+':z=x+y
        elif op=='-':z=x-y
        elif op=='*':z=x*y
        elif op=='/' and y and x%y==0:z=x//y
        else:raise ValueError('Illegal factor expression')
        if not 1<=z<=p.value_limit:raise ValueError('Factor expression exceeds bound')
        if i==len(expr)-1:
            if z!=values[n]:raise ValueError('Wrong synthesis target')
            trial[n]=(op,a,b);last=n
        elif z in known:last=known[z]
        else:
            last=len(trial);trial.append((op,a,b));nums.append(z);known[z]=last
        translated[len(values)+i]=last
    if last is None:return None
    return trial


def search(p,code,exe,offset_width=32,passes=3,seconds=90,min_cone=6):
    began=time.monotonic();changes=[];attempts=0
    for iteration in range(passes):
        remaining=seconds-(time.monotonic()-began)
        if remaining<=.01:break
        values,recipes,roots,qs=queries(p,code,min_cone)
        if not qs:break
        data=[f'{len(values)} {len(qs)} {p.value_limit} {offset_width}',' '.join(map(str,values))]
        for n,allowed in qs:
            cut=recipes.copy();cut[n]=None
            ancestors_saved=len(code)-sum(i>=len(p.starting_values) for i in reachable(cut,roots))
            # Replacing the root too must cost at most the removed ancestors
            # to deliver at least one saved instruction.
            bound=min(6,ancestors_saved)
            data.append(' '.join(map(str,[n,bound,len(allowed),*allowed])))
        try:
            result=subprocess.run([str(Path(exe).resolve())],input='\n'.join(data)+'\n',text=True,
                                  capture_output=True,check=True,timeout=remaining)
        except subprocess.TimeoutExpired:
            return code,{'changes':changes,'timed_out':True,'queries':attempts,'seconds':time.monotonic()-began}
        lines=iter(result.stdout.splitlines());proposals=[];attempts+=len(qs)
        for n,allowed in qs:
            got,count=map(int,next(lines).split())
            if got!=n or not 0<=count<=64:raise ValueError('Malformed factor response')
            for j in range(count):
                fields=next(lines).split();length=int(fields[0]);fields=fields[1:]
                if len(fields)!=3*length or not 1<=length<=6:raise ValueError('Bad expression length')
                expr=[(fields[i],int(fields[i+1]),int(fields[i+2])) for i in range(0,len(fields),3)]
                trial=materialize(p,values,recipes,roots,n,allowed,expr)
                cost=sum(i>=len(p.starting_values) for i in reachable(trial,roots))
                if cost<len(code):proposals.append((cost,n,trial))
        if next(lines,None) is not None:raise ValueError('Extra factor output')
        found=False
        for cost,n,trial in sorted(proposals,key=lambda x:(x[0],x[1])):
            for priority in ('original','demand','release','demand_reverse'):
                candidate=compile_graph(p,trial,roots,priority)
                if candidate is not None and len(candidate)<len(code):
                    validate_program(p,candidate)
                    changes.append({'before':len(code),'after':len(candidate),'node':n,'target':values[n]})
                    code=candidate;found=True;break
            if found:break
        if not found:break
    return code,{'changes':changes,'timed_out':False,'queries':attempts,'seconds':time.monotonic()-began}

