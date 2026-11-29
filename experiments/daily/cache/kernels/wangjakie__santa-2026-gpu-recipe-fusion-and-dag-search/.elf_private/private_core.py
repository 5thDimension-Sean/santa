import csv

import json
import os
import tempfile
import time

from dataclasses import dataclass

from pathlib import Path

MAX_COMMANDS = 4096

MAX_CELL_BYTES = 131072

csv.field_size_limit(MAX_CELL_BYTES)

@dataclass(frozen=True)
class Puzzle:
    id: str
    starts: tuple
    targets: frozenset
    limit: int
    registers: int

def load_puzzles(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as source:
        puzzles = [
            Puzzle(row['id'], tuple(json.loads(row['starting_values'])),
                   frozenset(json.loads(row['targets'])), int(row['value_limit']), int(row['registers']))
            for row in csv.DictReader(source)
        ]
    if len(puzzles) != 1000 or len({puzzle.id for puzzle in puzzles}) != 1000:
        raise ValueError('Expected the official puzzles.csv with 1,000 unique IDs.')
    return puzzles

def load_programs(path):
    programs = {}
    with Path(path).open(newline='', encoding='utf-8-sig') as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ['id', 'program']:
            raise ValueError(f'{Path(path).name} must contain the id and program columns.')
        for row in reader:
            key, cell = row['id'], row['program']
            if key in programs or cell is None or len(cell.encode('utf-8')) > MAX_CELL_BYTES:
                raise ValueError(f'{Path(path).name} has a duplicate ID or an invalid program cell for {key}.')
            programs[key] = json.loads(cell)
    return programs

def replay(puzzle, program):
    if not isinstance(program, list) or len(program) > MAX_COMMANDS:
        raise ValueError('A program must be an instruction list with at most 4,096 entries.')
    registers = list(puzzle.starts) + [None] * (puzzle.registers - len(puzzle.starts))
    remaining = set(puzzle.targets).difference(puzzle.starts)
    for instruction in program:
        if not isinstance(instruction, (list, tuple)) or len(instruction) != 4:
            raise ValueError('Each instruction needs one operator and three register indices.')
        op, a, b, dst = instruction
        if any(type(i) is not int or not 0 <= i < puzzle.registers for i in (a, b, dst)):
            raise ValueError(f'Invalid register index in {instruction}.')
        left, right = registers[a], registers[b]
        if left is None or right is None:
            raise ValueError('The instruction reads an uninitialized register.')
        if op == '+':
            result = left + right
        elif op == '-':
            result = left - right
        elif op == '*':
            result = left * right
        elif op == '/' and left % right == 0:
            result = left // right
        else:
            raise ValueError('Invalid operator or non-exact division.')
        if not 0 < result <= puzzle.limit:
            raise ValueError('An intermediate value is outside the allowed range.')
        registers[dst] = result
        remaining.discard(result)
    if remaining:
        raise ValueError(f'{puzzle.id} is missing {len(remaining)} target values.')
    return len(program)

def write_submission(path, puzzles, programs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', newline='', encoding='utf-8', delete=False,
                                     dir=path.parent, prefix=path.name+'.', suffix='.tmp') as file:
        scratch = Path(file.name)
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(('id', 'program'))
        for puzzle in puzzles:
            cell = json.dumps(programs[puzzle.id], separators=(',', ':'))
            if len(cell.encode('utf-8')) > MAX_CELL_BYTES:
                raise ValueError(f'The serialized program for {puzzle.id} exceeds the cell size limit.')
            writer.writerow((puzzle.id, cell))
    parsed = load_programs(scratch)
    if set(parsed) != {puzzle.id for puzzle in puzzles}:
        raise ValueError('The exported CSV must contain all official puzzle IDs.')
    score = sum(replay(puzzle, parsed[puzzle.id]) for puzzle in puzzles)
    for attempt in range(9):
        try:
            scratch.replace(path)
            break
        except PermissionError:
            if os.name != 'nt' or attempt == 8:
                raise
            time.sleep(min(.5, .02 * 2**attempt))
    return score
import random
from collections import Counter
def topological_order(graph, starts, targets):
    remaining = set()
    order = []
    visited = set(starts)

    def visit(v):
        if v in visited:
            return True
        if v in remaining or v not in graph:
            return False
        remaining.add(v)
        _, a, b = graph[v]
        if not (visit(a) and visit(b)):
            return False
        remaining.remove(v)
        visited.add(v)
        order.append(v)
        return True

    for target in targets:
        if not visit(target):
            return None
    return order


def allocate(graph, starts, targets, registers):
    initial = set(starts)
    rng = random.Random(sum(starts))
    roots = sorted(targets)
    for _ in range(12):
        order = topological_order(graph, initial, roots)
        if order is None:
            return None
        users = Counter(x for v in order for x in graph[v][1:])
        free = list(reversed(range(len(starts), registers)))
        mapping = {}
        for slot, value in enumerate(starts):
            if value in users and value not in mapping:
                mapping[value] = slot
            else:
                free.append(slot)
        tape = []
        for v in order:
            op, a, b = graph[v]
            i, j = mapping[a], mapping[b]
            for operand in (a, b):
                users[operand] -= 1
                if users[operand] == 0:
                    free.append(mapping.pop(operand))
            if not free:
                break
            dst = free[-1]
            tape.append([op, i, j, dst])
            if users[v]:
                mapping[v] = free.pop()
        else:
            return tape
        rng.shuffle(roots)
    return None


def exact_value(op, a, b):
    if op == "+": return a + b
    if op == "-": return a - b
    if op == "*": return a * b
    if op == "/" and b and a % b == 0: return a // b
    raise ValueError("Invalid arithmetic recipe.")

def graph_from_tape(puzzle, program):
    regs = dict(enumerate(puzzle.starts))
    graph = {}
    for op, left, right, dst in program:
        a, b = regs[left], regs[right]
        value = exact_value(op, a, b)
        regs[dst] = value
        if op in "+*" and a > b:
            a, b = b, a
        if value not in puzzle.starts:
            graph.setdefault(value, (op, a, b))
    return graph

def allocate_in_order(p, graph, order):
    remaining = Counter(x for v in order for x in graph[v][1:])
    slots, free = {}, list(range(len(p.starts), p.registers))
    for i, x in enumerate(p.starts):
        if remaining[x] and x not in slots:
            slots[x] = i
        else:
            free.append(i)
    program = []
    for value in order:
        op, a, b = graph[value]
        i, j = slots[a], slots[b]
        for operand in (a, b):
            remaining[operand] -= 1
            if remaining[operand] == 0:
                free.append(slots.pop(operand))
        if not free:
            return None
        dst = free[-1]
        program.append([op, i, j, dst])
        if remaining[value]:
            slots[value] = free.pop()
    return program


def pressure_allocate(p, graph):
    """Schedule independent operations that release registers first."""
    from collections import defaultdict
    order=topological_order(graph,p.starts,sorted(p.targets))
    if order is None:
        return None
    consumers=defaultdict(list)
    pending={}
    remaining=Counter()
    initial=set(p.starts)
    for v in order:
        _,a,b=graph[v]
        pending[v]=int(a not in initial)+int(b not in initial)
        for x in (a,b):
            consumers[x].append(v)
            remaining[x]+=1
    ready=[v for v in order if not pending[v]]
    schedule=[]
    while ready:
        def key(v):
            _,a,b=graph[v]
            releases=int(remaining[a]==2) if a==b else int(remaining[a]==1)+int(remaining[b]==1)
            return int(bool(remaining[v]))-releases
        v=min(ready,key=key)
        ready.remove(v)
        schedule.append(v)
        for x in graph[v][1:]:
            remaining[x]-=1
        for x in consumers[v]:
            pending[x]-=1
            if not pending[x]:
                ready.append(x)
    return allocate_in_order(p,graph,schedule)


def repair_schedule(p,graph,original):
    """Keep the known register order wherever a dependency rewrite permits it."""
    live=topological_order(graph,p.starts,sorted(p.targets))
    if live is None:return None
    required=set(live)
    roots=[v for v in original if v in required]
    roots.extend(v for v in live if v not in original)
    for sequence in (roots,list(reversed(roots))):
        order=topological_order(graph,p.starts,sequence)
        if order:
            result=allocate_in_order(p,graph,order)
            if result is not None:return result
    return None

def schedule_rewrite(p, graph, original):
    """Allocate a rewritten circuit, preserving feasible register lifetimes near the seed order."""
    tape=repair_schedule(p,graph,original)
    if tape is None: tape=allocate(graph,p.starts,p.targets,p.registers)
    if tape is None: tape=pressure_allocate(p,graph)
    if tape is not None:return tape
    sequence=topological_order(graph,p.starts,p.targets)
    if not sequence:return None
    needs=set(sequence)
    hint=[v for v in original if v in needs]
    hint.extend(v for v in sequence if v not in original)
    sequence=topological_order(graph,p.starts,hint)
    starts=list(dict.fromkeys(p.starts));first=len(starts)
    values=starts+sequence;indices={v:i for i,v in enumerate(values)}
    users=[0]*len(values);parents=[]
    for j,v in enumerate(sequence):
        pair=set(indices[x] for x in graph[v][1:])
        parents.append(tuple(pair))
        for x in pair:users[x]|=1<<j
    dependencies=[sum(1<<(x-first) for x in pair if x>=first) for pair in parents]
    all_steps=(1<<len(sequence))-1
    ready=sum(1<<j for j,dep in enumerate(dependencies) if not dep)
    initial_live=sum(bool(u) for u in users[:first])
    # At equal completed sets, all future register requirements are identical.
    beam=[(0,ready,initial_live,(),0)]
    for _ in sequence:
        states={}
        for done,available,live,path,deviation in beam:
            options=[];bits=available
            while bits:
                bit=bits&-bits;bits-=bit;j=bit.bit_length()-1
                remaining=all_steps^(done|bit)
                released=sum(not (users[x]&remaining) for x in parents[j])
                if live-released+1>p.registers:continue
                next_live=live-released+int(bool(users[first+j]&remaining))
                options.append((j,next_live))
            options.sort(key=lambda x:(max(0,x[1]-p.registers+5),x[0]))
            for j,next_live in options[:6]:
                bit=1<<j;acc=done|bit
                if acc in states:continue
                candidates=users[first+j];next_ready=available^bit
                while candidates:
                    q=candidates&-candidates;candidates-=q;k=q.bit_length()-1
                    if not dependencies[k]&~acc:next_ready|=q
                penalty=deviation+abs(j-len(path))
                states[acc]=(acc,next_ready,next_live,path+(j,),penalty)
        if not states:return None
        beam=sorted(states.values(),key=lambda s:(max(0,s[2]-p.registers+5),s[4],s[2]))[:40]
    return allocate_in_order(p,graph,[sequence[j] for j in beam[0][3]])

