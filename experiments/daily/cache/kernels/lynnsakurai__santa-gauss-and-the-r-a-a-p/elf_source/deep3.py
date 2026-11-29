import subprocess
from optimize import graph,reachable,compile_graph
from core import validate_program

def queries(p, code, min_cone=4):
    values, recipes, roots, k = graph(p, code)
    needed = reachable(recipes, roots)
    users = {n: set() for n in range(len(values))}
    for n in needed:
        if recipes[n]:
            for a in recipes[n][1:]:
                users[a].add(n)
    result = []
    for n in sorted(needed):
        if n < k:
            continue
        cone, todo = {n}, list(recipes[n][1:])
        while todo:
            a = todo.pop()
            if a >= k and a not in roots and a not in cone and users[a] <= cone:
                cone.add(a)
                todo.extend(recipes[a][1:])
        if len(cone) < min_cone:
            continue
        descendants, todo = {n}, [n]
        while todo:
            a = todo.pop()
            for b in users[a] - descendants:
                descendants.add(b)
                todo.append(b)
        # Initial values are free resources even when the incumbent never used
        # them. Omitting them silently excludes valid alternative constructions.
        allowed_set = (needed - cone - descendants) | set(range(k))
        boundary = {a for v in cone for a in recipes[v][1:] if a in allowed_set}
        # Expose true cut leaves first, then small reusable constants. This
        # bounds the local branch while retaining a global catalogue for its mate.
        allowed = sorted(allowed_set, key=lambda a: (a not in boundary, values[a], a))
        result.append((n, allowed))
    return values, recipes, roots, result

def search(p, code, executable, passes=5, depth=3):
    changes = []
    for iteration in range(passes):
        values, recipes, roots, qs = queries(p, code, depth+1)
        if not qs:
            break
        data = [f'{len(values)} {len(qs)} {p.value_limit}', ' '.join(map(str,values))]
        for n, allowed in qs:
            data.append(' '.join(map(str, [n, len(allowed)] + allowed)))
        process = subprocess.run([str(executable)], input='\n'.join(data)+'\n',
                                 text=True, capture_output=True, check=True, timeout=120)
        lines = iter(process.stdout.splitlines())
        candidates = []
        for n, allowed in qs:
            got_n, count = map(int, next(lines).split())
            if n != got_n:
                raise ValueError('Accelerator protocol mismatch')
            for _ in range(count):
                fields = next(lines).split()
                if len(fields) not in (9,12):
                    raise ValueError('Accelerator returned malformed expression')
                expr = [(fields[i], int(fields[i+1]), int(fields[i+2])) for i in range(0,len(fields),3)]
                trial = recipes + expr[:-1]
                trial[n] = expr[-1]
                cost = sum(a >= len(p.starting_values) for a in reachable(trial, roots))
                if cost < len(code):
                    candidates.append((cost, n, trial))
        improved = False
        for cost, n, trial in sorted(candidates, key=lambda x: (x[0], x[1])):
            for priority in ('original', 'release'):
                candidate = compile_graph(p, trial, roots, priority)
                if candidate is not None and len(candidate) < len(code):
                    validate_program(p, candidate)
                    changes.append({'old':len(code), 'new':len(candidate), 'node':n})
                    code = candidate
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return code, changes
