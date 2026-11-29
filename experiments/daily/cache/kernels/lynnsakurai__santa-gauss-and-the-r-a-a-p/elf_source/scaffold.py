"""Joint, cycle-safe rewrites around shifted-target common factors."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from functools import lru_cache
from pathlib import Path
import subprocess,time
from core import validate_program,read_submission
from experiment import load,save
from optimize import graph,reachable,compile_graph,catalogue,inverse


def discover(p,exe,extent=12,timeout=10):
    if max(p.targets)<1000000:return []
    data=f'{len(p.targets)} {extent} 1000000\n'+' '.join(map(str,p.targets))+'\n'
    done=subprocess.run([str(Path(exe).resolve())],input=data,text=True,capture_output=True,check=True,timeout=timeout)
    rows=iter(done.stdout.splitlines());count=int(next(rows));out=[]
    if not 0<=count<=200000:raise ValueError('Bad scaffold count')
    for _ in range(count):
        fields=list(map(int,next(rows).split()));g,n=fields[:2]
        if len(fields)!=2+2*n or g<1:raise ValueError('Bad scaffold')
        links=[]
        for i,e in zip(fields[2::2],fields[3::2]):
            if not 0<=i<len(p.targets) or abs(e)>extent or (p.targets[i]-e)%g:raise ValueError('Invalid common factor')
            q=(p.targets[i]-e)//g
            if q<1:raise ValueError('Nonpositive cofactor')
            links.append((p.targets[i],q,e))
        if g<=p.value_limit:out.append((g,links))
    if next(rows,None) is not None:raise ValueError('Trailing scaffold data')
    return out


def improve(p,code,exe,seconds=30,extent=12,cap=24):
    begin=time.monotonic();deadline=begin+seconds
    candidates=discover(p,exe,extent,max(.1,seconds));values,recipes,roots,k=graph(p,code)
    needed=reachable(recipes,roots);free=needed|set(range(k));users={a:set() for a in range(len(values))}
    # Target roots are their first occurrences, not an arbitrary later write of
    # the same value. A later duplicate may still serve a different target.
    index={values[a]:a for a in roots}
    for n in needed:
        if recipes[n]:
            for a in recipes[n][1:]:users[a].add(n)
    descendants={}
    for root in roots:
        seen={root};todo=[root]
        while todo:
            a=todo.pop()
            for b in users[a]-seen:seen.add(b);todo.append(b)
        descendants[root]=seen
    # Whole-program costs are evaluated after simultaneous rewrites, not by
    # adding per-target savings that could double-count shared ancestors.
    weights={}
    for root in roots:
        rs=recipes.copy();rs[root]=None
        weights[root]=len(code)-sum(a>=k for a in reachable(rs,roots))
    ranked=sorted(candidates,key=lambda item:(-sum(weights.get(index[t],0) for t,q,e in item[1]),-len(item[1]),item[0]))[:cap]
    bank=catalogue(values,free,p.value_limit);best=code;detail={'candidates':len(candidates),'scaffolds_tested':0,'groups_tested':0,'changes':[]}
    for g,links in ranked:
        if time.monotonic()>deadline:break
        detail['scaffolds_tested']+=1
        links=[link for link in links if 1<=g*link[1]<=p.value_limit]
        links=sorted(links,key=lambda link:(-weights.get(index[link[0]],0),link[0]))
        # Rebuild all linked targets and leave-one-out anchor alternatives.
        groups=[links]
        anchors=sorted(set(range(min(len(links),2)))|set(range(max(0,len(links)-6),len(links))))
        groups.extend([x for j,x in enumerate(links) if j!=i] for i in anchors)
        if len(links)>3:groups.extend(links[:n] for n in (2,3,4) if n<len(links))
        seen_groups=set()
        for group in groups:
            if not group or time.monotonic()>deadline:break
            key=tuple(sorted(t for t,q,e in group))
            if key in seen_groups:continue
            seen_groups.add(key);detail['groups_tested']+=1
            outputs={index[t] for t,q,e in group}
            forbidden=set().union(*(descendants[r] for r in outputs))
            # Only the frozen remainder is free. Treating removable private
            # ancestors as free would keep an expensive incumbent construction
            # merely because its result is already present in the old tape.
            frozen=recipes.copy()
            for root in outputs:frozen[root]=None
            retained=reachable(frozen,roots)|set(range(k))
            allowed=(free-forbidden)&retained
            leaves=sorted(allowed,key=lambda a:values[a]);lookup={values[a]:a for a in leaves}
            def direct(x):
                if x in lookup:return lookup[x]
                for op,a,b in bank.get(x,()):
                    if a in allowed and b in allowed:return (op,a,b)
                return None
            @lru_cache(None)
            def make(x):
                direct_expr=direct(x)
                if direct_expr is not None:return direct_expr
                for a in leaves:
                    for op,reverse,h in inverse(x,values[a],p.value_limit):
                        inside=direct(h)
                        if inside is not None:return (op,inside,a) if reverse else (op,a,inside)
                return None
            alternatives=[]
            ge=make(g)
            if ge is not None:alternatives.append(ge)
            # An unchanged target may act as an anchor for a shared helper.
            # Building this helper can cost >2 operations yet pay off globally.
            for at,aq,ae in links:
                if index[at] not in allowed or not 1<=at-ae<=p.value_limit:continue
                numerator=index[at]
                if ae:
                    ee=make(abs(ae))
                    if ee is None:continue
                    numerator=('-' if ae>0 else '+',numerator,ee)
                if aq==1:alternatives.append(numerator)
                else:
                    qe=make(aq)
                    if qe is not None:alternatives.append(('/',numerator,qe))
            def expression_cost(expr):
                seen=set()
                def visit(e):
                    if isinstance(e,int) or e in seen:return
                    seen.add(e);visit(e[1]);visit(e[2])
                visit(expr);return len(seen)
            ge=min(alternatives,key=expression_cost) if alternatives else None
            if ge is None:continue
            formula=[]
            for t,q,e in group:
                qe=make(q) if q!=1 else None
                if q!=1 and qe is None:break
                te=ge if q==1 else ('*',ge,qe)
                if e:
                    ee=make(abs(e))
                    if ee is None:break
                    te=('+' if e>0 else '-',te,ee)
                formula.append((index[t],te))
            if len(formula)!=len(group):continue
            trial=recipes.copy();nums=values.copy();known=dict(lookup)
            def materialize(expr):
                if isinstance(expr,int):return expr
                op,left,right=expr;a=materialize(left);b=materialize(right);x,y=nums[a],nums[b]
                if op=='+':z=x+y
                elif op=='-':z=x-y
                elif op=='*':z=x*y
                elif op=='/' and y and x%y==0:z=x//y
                else:raise ValueError('Illegal shared expression')
                if not 1<=z<=p.value_limit:raise ValueError('Shared expression out of bounds')
                if z in known:return known[z]
                node=len(trial);trial.append((op,a,b));nums.append(z);known[z]=node;return node
            aliases={n:materialize(expr) for n,expr in formula}
            for n,re in enumerate(trial):
                if re:
                    op,a,b=re;trial[n]=(op,aliases.get(a,a),aliases.get(b,b))
            new_roots={aliases.get(r,r) for r in roots}
            cost=sum(a>=k for a in reachable(trial,new_roots))
            if cost>=len(best):continue
            for schedule in ('original','demand','release','demand_reverse'):
                proposed=compile_graph(p,trial,new_roots,schedule)
                if proposed is not None and len(proposed)<len(best):
                    validate_program(p,proposed)
                    detail['changes'].append({'before':len(best),'after':len(proposed),'factor':g,'targets':list(key)})
                    best=proposed;break
    detail.update(seconds=time.monotonic()-begin,timed_out=time.monotonic()>deadline)
    return best,detail

