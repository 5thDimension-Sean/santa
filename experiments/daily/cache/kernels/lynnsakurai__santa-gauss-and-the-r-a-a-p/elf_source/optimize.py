from collections import Counter
import heapq,math
from core import validate_program

def graph(p, program):
    """Each register write becomes a different node, even for equal values."""
    k = len(p.starting_values)
    values, recipes = list(p.starting_values), [None] * k
    regs = list(range(k)) + [None] * (48 - k)
    first = {v: i for i, v in enumerate(values)}
    for op, a, b, dst in program:
        a, b = regs[a], regs[b]
        x, y = values[a], values[b]
        value = x+y if op == '+' else x-y if op == '-' else x*y if op == '*' else x//y
        node = len(values)
        values.append(value)
        recipes.append((op, a, b))
        regs[dst] = node
        first.setdefault(value, node)
    roots = {first[t] for t in p.targets}
    return values, recipes, roots, k

def reachable(recipes, roots):
    needed, todo = set(), list(roots)
    while todo:
        n = todo.pop()
        if n in needed:
            continue
        needed.add(n)
        if recipes[n] is not None:
            todo.extend(recipes[n][1:])
    return needed

def compile_graph(p, recipes, roots, priority='original'):
    needed = reachable(recipes, roots)
    k = len(p.starting_values)
    demand_rank = {}
    if priority.startswith('demand'):
        state = {}
        def visit(n):
            if state.get(n) == 1:
                return False
            if state.get(n) == 2:
                return True
            state[n] = 1
            if recipes[n] is not None:
                for a in recipes[n][1:]:
                    if not visit(a):
                        return False
            state[n] = 2
            demand_rank[n] = len(demand_rank)
            return True
        for n in sorted(roots, reverse=priority.endswith('reverse')):
            if not visit(n):
                return None
    users = {n: set() for n in needed}
    indegree = {}
    uses = Counter()
    for n in needed:
        if recipes[n] is None:
            continue
        _, a, b = recipes[n]
        indegree[n] = len({a, b} - set(range(k)))
        for src in (a, b):
            users[src].add(n)
            uses[src] += 1
    positions = {n: n for n in range(k) if uses[n]}
    free = set(range(48)) - set(positions.values())
    ready = [n for n in indegree if indegree[n] == 0]
    heapq.heapify(ready)
    code, done = [], set(range(k))
    while ready:
        if priority.startswith('demand'):
            n = min(ready, key=demand_rank.get)
            ready.remove(n)
            heapq.heapify(ready)
        elif priority == 'release':
            def rank(n):
                counts = Counter(recipes[n][1:])
                freed = sum(uses[a] == count for a, count in counts.items())
                return (-freed, n)
            n = min(ready, key=rank)
            ready.remove(n)
            heapq.heapify(ready)
        else:
            n = heapq.heappop(ready)
        op, a, b = recipes[n]
        ra, rb = positions[a], positions[b]
        for src in (a, b):
            uses[src] -= 1
            if uses[src] == 0:
                free.add(positions.pop(src))
        if not free:
            return None  # would require more than 48 registers
        dst = min(free)
        free.remove(dst)
        code.append([op, ra, rb, dst])
        positions[n] = dst
        if uses[n] == 0:
            free.add(positions.pop(n))
        done.add(n)
        for consumer in users[n]:
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                heapq.heappush(ready, consumer)
    if not needed.issubset(done):
        return None  # cycle
    validate_program(p, code)
    return code

def catalogue(values, needed, limit):
    """Bounded alternative representations, using exact Python integers."""
    entries = {}
    nodes = sorted(needed)
    for ia, a in enumerate(nodes):
        x = values[a]
        for b in nodes[:ia+1]:
            y = values[b]
            options = [('+', a, b, x+y), ('*', a, b, x*y)]
            if x > y:
                options.append(('-', a, b, x-y))
            if y > x:
                options.append(('-', b, a, y-x))
            if x % y == 0:
                options.append(('/', a, b, x//y))
            if y % x == 0:
                options.append(('/', b, a, y//x))
            for op, left, right, value in options:
                if 0 < value <= limit:
                    representations = entries.setdefault(value, [])
                    # More than one representative matters when the first is
                    # excluded because it depends on the node being rewritten.
                    if len(representations) < 4:
                        representations.append((op, left, right))
    return entries

def inverse(t, a, limit):
    if t > a:
        yield '+', False, t-a
    if a > t:
        yield '-', False, a-t
    if t+a <= limit:
        yield '-', True, t+a
    if t % a == 0:
        yield '*', False, t//a
    if a % t == 0:
        yield '/', False, a//t
    if t*a <= limit:
        yield '/', True, t*a
