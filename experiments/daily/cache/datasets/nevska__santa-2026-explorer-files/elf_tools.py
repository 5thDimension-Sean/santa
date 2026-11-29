# elf_tools.py, Nevska, Santa 2026. Apache License 2.0.
# Exact verifier for the Elf Calculator, its step-by-step simulation (trace) and a simple baseline builder.
# solve_baseline writes its programs from scratch.
import json

OPS = ('+', '-', '*', '/')
MAX_STEPS = 4096          # official: at most 4096 instructions per program
REGISTERS = 48
CEILING = 10 ** 18        # official value_limit ceiling
MAX_CELL_BYTES = 131072   # official: a program cell holds at most 131072 bytes


def _integer_token(s):
    if len(s.lstrip('-')) > 4:
        raise ValueError('BAD_JSON: integer token too long')
    return int(s)


def _not_an_integer(_):
    raise ValueError('BAD_JSON: integer tokens only')


def parse_program_cell(cell):
    """Read a program cell of a submission as the competition metric reads it: JSON text of at most 131072 bytes,
    integer tokens only (no 1.0, no 1e2, at most four digits), a list of [op, i, j, d] with op one of + - * / and
    integer register indexes. Returns the program as a list, or raises ValueError naming the broken rule."""
    if not isinstance(cell, str):
        raise ValueError('BAD_JSON: the program cell must be text')
    if len(cell) > MAX_CELL_BYTES or len(cell.encode('utf-8')) > MAX_CELL_BYTES:
        raise ValueError('PROGRAM_CELL_TOO_LARGE: over %d bytes' % MAX_CELL_BYTES)
    if '{' in cell or cell.count('[') > MAX_STEPS + 1:      # only then can the nesting go deeper than two levels
        depth, quoted, escaped = 0, False, False
        for c in cell:
            if quoted:
                if escaped:
                    escaped = False
                elif c == '\\':
                    escaped = True
                elif c == '"':
                    quoted = False
            elif c == '"':
                quoted = True
            elif c in '[{':
                depth += 1
                if depth > 2:
                    raise ValueError('BAD_SHAPE: excess nesting')
            elif c in ']}':
                depth -= 1
    try:
        program = json.loads(cell, parse_int=_integer_token, parse_float=_not_an_integer, parse_constant=_not_an_integer)
    except ValueError as e:
        if str(e).startswith('BAD_JSON'):
            raise
        raise ValueError('BAD_JSON: invalid JSON') from None
    except RecursionError:
        raise ValueError('BAD_JSON: invalid JSON') from None
    check_shape(program)
    return program


def check_shape(program):
    """The shape rules of the metric (steps are numbered from 1 in the messages, as in the metric and the workshop): a list of at most 4096 instructions, each [op, i, j, d] with nothing nested,
    op a string among + - * /, and i, j, d integers (not booleans, not floats). Raises ValueError otherwise."""
    if not isinstance(program, list):
        raise ValueError('BAD_SHAPE: the program must be a list')
    if len(program) > MAX_STEPS:
        raise ValueError('PROGRAM_TOO_LONG: %d instructions, over the %d limit' % (len(program), MAX_STEPS))
    for n, ins in enumerate(program):
        if not isinstance(ins, (list, tuple)):
            raise ValueError('BAD_SHAPE: step %d is not a list' % (n + 1))
        if any(isinstance(x, (list, tuple, dict)) for x in ins):
            raise ValueError('BAD_SHAPE: step %d has excess nesting' % (n + 1))
        if len(ins) != 4:
            raise ValueError('BAD_SHAPE: step %d does not have four elements' % (n + 1))
        if type(ins[0]) is not str or ins[0] not in OPS:
            raise ValueError('BAD_OPERATOR: step %d, the operator must be one of + - * /' % (n + 1))
        if any(type(x) is not int for x in ins[1:]):
            raise ValueError('BAD_INDEX_TYPE: step %d, register indexes must be integers' % (n + 1))


def _replay(start, targets, value_limit, registers, program):
    """The replay shared by verify and trace: yields (n, op, i, j, d, value, new_target, live) for each step, where
    new_target is the target first covered at that step (else None) and live the count of non-empty registers after
    it; raises ValueError at the first broken rule, and at the end when a target was never produced."""
    check_shape(program)
    reg = [None] * registers
    for i, v in enumerate(start):
        reg[i] = int(v)
    limit = int(value_limit)
    seen = set(int(v) for v in start)
    wanted = set(int(t) for t in targets)
    live = sum(1 for x in reg if x is not None)
    for n, ins in enumerate(program):
        op = ins[0]
        i, j, d = ins[1], ins[2], ins[3]
        if not (0 <= i < registers and 0 <= j < registers and 0 <= d < registers):
            raise ValueError('step %d: register index out of range 0..%d' % (n + 1, registers - 1))
        a, b = reg[i], reg[j]
        if a is None or b is None:
            raise ValueError('step %d: reads an empty register' % (n + 1))
        if op == '+':
            v = a + b
        elif op == '-':
            if a <= b:
                raise ValueError('step %d: %d - %d is not a positive integer' % (n + 1, a, b))
            v = a - b
        elif op == '*':
            v = a * b
        elif op == '/':
            if b == 0 or a % b != 0:
                raise ValueError('step %d: %d / %d is not an exact division' % (n + 1, a, b))
            v = a // b
        else:
            raise ValueError('step %d: unknown operator %r' % (n + 1, op))
        if v > limit:
            raise ValueError('step %d: result %d exceeds value_limit %d' % (n + 1, v, limit))
        if reg[d] is None:
            live += 1
        reg[d] = v
        new = v if v in wanted and v not in seen else None
        seen.add(v)
        yield n, op, i, j, d, v, new, live
    missing = [int(t) for t in targets if int(t) not in seen]
    if missing:
        raise ValueError('%d target(s) never produced (e.g. %d)' % (len(missing), missing[0]))


def verify(start, targets, value_limit, registers, program):
    """Replay a program under the official rules with exact integer arithmetic.
    Returns a dict with 'length', 'peak_live' and 'ops', or raises ValueError at the first broken rule.
    A target counts as soon as its value appears in a register at any step, including the starting
    registers, and stays counted after the register is overwritten."""
    peak = sum(1 for v in start)
    ops = {'+': 0, '-': 0, '*': 0, '/': 0}
    for n, op, i, j, d, v, new, live in _replay(start, targets, value_limit, registers, program):
        ops[op] += 1
        if live > peak:
            peak = live
    return {'length': len(program), 'peak_live': peak, 'ops': ops}


def trace(start, targets, value_limit, registers, program):
    """Replay a program as verify does (same rules, same errors) and return one row per step: step (from 1), op,
    i, j, d, value, new_target (the target first covered at this step, else None) and registers_used (non-empty
    registers after the step)."""
    return [{'step': n + 1, 'op': op, 'i': i, 'j': j, 'd': d, 'value': v, 'new_target': new, 'registers_used': live}
            for n, op, i, j, d, v, new, live in _replay(start, targets, value_limit, registers, program)]


def solve_baseline(start, targets, value_limit, registers=48, greedy=True):
    """Build a valid program, without aiming for the leaderboard. For each missing target, look for one
    operation (or two, when greedy) on values already in the registers; otherwise add up the binary digits
    of the target from a shared table of powers of two. Starting values and targets still to be produced are
    never overwritten. greedy=False gives the plain binary build used by solve_naive."""
    limit = int(value_limit)
    reg = [None] * registers
    v2s = {}
    seeds = set()
    for i, v in enumerate(start):
        v = int(v)
        reg[i] = v
        v2s.setdefault(v, i)
        seeds.add(v)
    prog = []
    pending = set(int(t) for t in targets)

    def present():
        return [reg[s] for s in range(registers) if reg[s] is not None]

    POW_CAP = 30                       # shared table of powers 2^0..2^30: at most 31 registers
    powers = set()

    def free_slot(protect):
        for s in range(registers):
            if reg[s] is None:
                return s
        # evict scratch first, then table powers (they can be rebuilt), then seeds; never a protected value
        for skip in ((seeds, pending, powers), (seeds, pending), (pending,), ()):
            for s in range(registers):
                v = reg[s]
                if v not in protect and not any(v in group for group in skip):
                    return s
        return registers - 1

    def put(v, protect=()):
        v = int(v)
        s0 = v2s.get(v)
        if s0 is not None and reg[s0] == v:
            return s0
        s = free_slot(set(protect) | {v})
        old = reg[s]
        if old is not None and v2s.get(old) == s:
            v2s.pop(old, None)
        reg[s] = v
        v2s[v] = s
        return s

    def emit(op, i, j, protect=()):
        a, b = reg[i], reg[j]
        v = a + b if op == '+' else a - b if op == '-' else a * b if op == '*' else a // b
        d = put(v, protect)
        prog.append([op, i, j, d])
        return v

    def ensure_one(protect=()):
        s = v2s.get(1)
        if s is not None and reg[s] == 1:
            return s
        s0 = next((s for s in range(registers) if reg[s]), None)
        return emit('/', s0, s0, protect)

    def get_pow(e):                    # slot holding 2**e, extending the shared table by doubling the highest power present
        want = 1 << e
        s = v2s.get(want)
        if s is not None and reg[s] == want:
            return s
        k = e - 1
        while k >= 1 and not (v2s.get(1 << k) is not None and reg[v2s[1 << k]] == (1 << k)):
            k -= 1
        cur = 1 << k if k >= 1 else 1
        if cur == 1:
            ensure_one(powers)
            powers.add(1)
        while cur < want:
            cur = emit('+', v2s[cur], v2s[cur], {1, cur} | powers)
            powers.add(cur)
        return v2s[want]

    def build_bits(t):                 # binary method with a shared table: t is the sum of its set-bit powers
        bits = [i for i in range(t.bit_length()) if (t >> i) & 1]
        for i in reversed(bits):
            get_pow(i)
        acc = 1 << bits[-1]
        for i in reversed(bits[:-1]):
            acc = emit('+', v2s[acc], v2s[1 << i], {1, acc} | powers)
        return v2s[t]

    def build_binary(t, protect=()):
        ensure_one(protect)
        cur = 1
        for bit in bin(int(t))[2:][1:]:
            cur = emit('+', v2s[cur], v2s[cur], set(protect) | {1, cur})          # double
            if bit == '1':
                cur = emit('+', v2s[cur], v2s[1], set(protect) | {1, cur})        # + 1
        return v2s[t]

    def one_op(t):                                                    # t = a op c, with a and c present
        vals = present()
        vs = set(vals)
        for a in vals:
            c = t - a
            if c > 0 and c in vs and t <= limit:
                return emit('+', v2s[a], v2s[c])
            c = a - t
            if c > 0 and c in vs:
                return emit('-', v2s[a], v2s[c])
            if t % a == 0:
                c = t // a
                if c in vs and t <= limit:
                    return emit('*', v2s[a], v2s[c])
            if a % t == 0:
                c = a // t
                if c in vs:
                    return emit('/', v2s[a], v2s[c])
        return None

    def two_op(t):                                                    # t = (a*b) op c, with a, b, c present
        vals = present()
        vs = set(vals)
        for a in vals:
            for b in vals:
                p = a * b
                if p > limit:
                    continue
                for op, c in (('+', t - p), ('-', p - t), ('/', p // t if p % t == 0 else 0)):
                    if c > 0 and c in vs and (op != '+' or t <= limit):
                        if p not in vs:
                            emit('*', v2s[a], v2s[b], {c})
                        return emit(op, v2s[p], v2s[c])
        return None

    for t in sorted(set(pending)):
        s = v2s.get(t)
        if not (s is not None and reg[s] == t):                       # not already present (a seed counts)
            done = one_op(t)
            if done is None and greedy:
                done = two_op(t)
            if done is None:
                if greedy and t.bit_length() <= POW_CAP + 1:
                    build_bits(t)              # shared power table (baseline)
                else:
                    build_binary(t)            # from 1 for each target (solve_naive, or values above 2^31)
        pending.discard(t)                                            # covered for good: its register may be reused
    return prog


def solve_naive(start, targets, value_limit, registers=48):
    """Plain binary build: one-operation reuse only, otherwise each missing target is rebuilt from 1."""
    return solve_baseline(start, targets, value_limit, registers, greedy=False)


def score_submission(rows, specs):
    """rows: iterable of (id, program). specs: dict id -> (start, targets, value_limit).
    Returns the total instruction count, raising ValueError on the first invalid program."""
    total = 0
    for pid, program in rows:
        start, targets, limit = specs[pid]
        try:
            total += verify(start, targets, limit, REGISTERS, program)['length']
        except ValueError as e:
            raise ValueError('%s: %s' % (pid, e)) from None
    return total
