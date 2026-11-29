# -*- coding: utf-8 -*-
"""Helpers of the Santa 2026 Explorer notebook: file lookup, the cover and workshop page, the puzzle summary, an
exploratory figure drawn from aggregates only, the reference submission written to the notebook output (programs by
the author from nevska_programs.json, solve_baseline for the other puzzles), and your own submission (found among the
inputs of your copy, opened in the workshop, compared with the reference, edits written back to the Output).

The competition rules are checked by elf_tools.verify. This module reads files, embeds the workshop and writes files.
Copyright 2026 Nevska, Apache License 2.0.
"""
import csv
import hashlib
import html
import itertools
import json
import math
import os
from math import gcd

SMALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
INPUT_ROOT = os.environ.get('SANTA_INPUT') or '/kaggle/input'
EDITED_SUBMISSION_NAME = 'my_submission_edited.csv'   # your file with your edits (write_edit)
EDITED_PROGRAMS_NAME = 'edited_programs.csv'          # the edited programs alone, when no file of yours is attached
_ALPHA = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'   # register k is written _ALPHA[k]
csv.field_size_limit(1 << 30)


def locate(*names, root=None):
    """The first folder under root (the input folder by default) that holds every file in names, or None."""
    for base, dirs, files in os.walk(root or INPUT_ROOT, followlinks=True):
        dirs.sort()
        if all(n in files for n in names):
            return base
    return None


def data_folder():
    """Folder of the competition files: SANTA_DATA when set, otherwise found under the input folder."""
    data = os.environ.get('SANTA_DATA') or locate('puzzles.csv', 'practice_puzzles.csv', 'sample_submission.csv')
    if not data:
        raise FileNotFoundError('Attach the Santa 2026 competition data (or set SANTA_DATA).')
    return data


def show_cover(files):
    """Display the cover picture (cover.png of the support files), as wide as the workshop, when present."""
    import base64
    from IPython.display import HTML, display
    path = os.path.join(files, 'cover.png')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            data = base64.b64encode(f.read()).decode('ascii')
        display(HTML('<img src="data:image/png;base64,%s" alt="Santa 2026 Explorer" '
                     'style="width:100%%;height:auto;border-radius:16px;display:block;margin-bottom:12px">' % data))


def show_workshop(files, height=1100, mine=None, data=None, ref=None):
    """Display the workshop in its own iframe, so its styles stay apart from the notebook. It reports its height.
    data: the competition folder, read for the practice puzzles of the examples. With mine (a Mine with a file,
    found in your copy), the workshop opens on your submission and the puzzles. With ref (a Reference whose programs
    file was found), the page also holds the reference submission: its programs by id, and no puzzle value."""
    from IPython.display import HTML, display
    display(HTML(workshop_html(files, height, mine, data, ref)))


def examples_with_puzzles(files, data):
    """The workshop examples: ids and programs from examples.json, completed with their practice puzzles read from the
    competition data during the run (the support files hold no competition data)."""
    with open(os.path.join(files, 'examples.json'), encoding='utf-8') as f:
        examples = json.load(f)
    rows = {}
    if data and os.path.exists(os.path.join(data, 'practice_puzzles.csv')):
        with open(os.path.join(data, 'practice_puzzles.csv'), encoding='utf-8', newline='') as f:
            rows = {r['id']: r for r in csv.DictReader(f)}
    out = []
    for e in examples:
        r = rows.get(e['id'])
        if r is not None:
            out.append({'id': e['id'], 'family': r['family'], 'tier': r['design_tier'],
                        'lower_bound': int(r['lower_bound']), 'start': json.loads(r['starting_values']),
                        'targets': json.loads(r['targets']), 'limit': int(r['value_limit']),
                        'public': e['public'], 'naive': e['naive']})
    return out


def _json_block(element_id, obj):
    """A JSON data block for the page, safe inside a script element and inside the srcdoc attribute."""
    text = json.dumps(obj, separators=(',', ':'), ensure_ascii=True)
    text = text.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return '<script type="application/json" id="%s">%s</script>\n' % (element_id, text)


def pack_program(prog):
    """A program as 4 characters per instruction (op, then registers i, j, d), or None when it cannot be written
    that way exactly (then the page gets the cell as it is in the file)."""
    out = []
    for ins in prog if isinstance(prog, list) else [None]:
        if not (isinstance(ins, list) and len(ins) == 4 and ins[0] in ('+', '-', '*', '/')
                and all(type(x) is int and 0 <= x < len(_ALPHA) for x in ins[1:])):
            return None
        out.append(ins[0] + _ALPHA[ins[1]] + _ALPHA[ins[2]] + _ALPHA[ins[3]])
    return ''.join(out)


def unpack_program(text):
    """The inverse of pack_program: the program written with 4 characters per instruction, as a list of [op, i, j, d].
    A text that starts with [ is a program cell, read by elf_tools.parse_program_cell as the metric reads it. Raises
    ValueError when the text cannot be read."""
    import elf_tools
    if not isinstance(text, str):
        raise ValueError('a packed program must be text')
    if text.startswith('['):
        return elf_tools.parse_program_cell(text)
    if len(text) % 4:
        raise ValueError('a packed program has 4 characters per instruction')
    prog = []
    for k in range(0, len(text), 4):
        op, regs = text[k], text[k + 1:k + 4]
        if op not in ('+', '-', '*', '/') or any(c not in _ALPHA for c in regs):
            raise ValueError('step %d cannot be unpacked' % (k // 4 + 1))
        prog.append([op] + [_ALPHA.index(c) for c in regs])
    return prog


def puzzle_key(starting_values, targets, value_limit):
    """The key of a puzzle in nevska_programs.json, which holds none of its values: the SHA-256 of
    [starting_values, targets, value_limit] written as compact JSON, with integers."""
    text = json.dumps([[int(v) for v in starting_values], [int(t) for t in targets], int(value_limit)],
                      separators=(',', ':'))
    return hashlib.sha256(text.encode('ascii')).hexdigest()


def _embedded_data(mine):
    """The puzzles and your submission, as the page reads them (only for a file of yours, in your own copy). Only the
    ids of puzzles.csv travel; a program that the metric would not read travels as its cell, for the page to flag."""
    import elf_tools
    puzzles = {}
    for r in mine.puzzles.itertuples():
        puzzles[r.id] = [','.join(str(int(v)) for v in r.starting_values), ','.join(str(int(t)) for t in r.targets),
                         str(int(r.value_limit)), int(r.registers)]
    order = [pid for pid in mine.order if pid in puzzles]
    packed, raw = {}, {}
    for pid in order:
        try:
            p = pack_program(elf_tools.parse_program_cell(mine.raw[pid]))
        except ValueError:
            p = None
        if p is None:
            raw[pid] = mine.raw[pid]
        else:
            packed[pid] = p
    return (_json_block('elfPZ', puzzles) +
            _json_block('elfSUB', {'name': os.path.basename(mine.path), 'order': order, 'dup': mine.dup,
                                   'packed': packed, 'raw': raw}))


def _reference_data(ref):
    """The reference submission as the page reads it (block elfREF): the ids in the order of puzzles.csv, each program
    packed (or as its compact cell when it cannot be packed), and its source by id ('n' a program by the author, 'b'
    solve_baseline). No puzzle value travels."""
    packed, raw = {}, {}
    for pid in ref.order:
        p = pack_program(ref.programs[pid])
        if p is None:
            raw[pid] = json.dumps(ref.programs[pid], separators=(',', ':'))
        else:
            packed[pid] = p
    return _json_block('elfREF', {'asof': ref.asof, 'total': ref.total, 'order': list(ref.order), 'packed': packed,
                                  'raw': raw, 'mode': {pid: ref.mode[pid] for pid in ref.order}})


def workshop_html(files, height=1100, mine=None, data=None, ref=None):
    """The HTML that show_workshop displays: a sandboxed iframe holding the page (its six hand-made examples are in the
    page itself; no competition puzzle is embedded), plus your submission and the puzzles when mine holds a file of
    yours, and the reference submission (block elfREF, programs by id) when ref holds its programs file."""
    with open(os.path.join(files, 'elf_calculator_bench.html'), encoding='utf-8') as f:
        page = f.read()
    examples = '[]'   # no practice puzzle in the public page (rule B.4.b); the hand-made examples are in the page
    data_blocks = _embedded_data(mine) if mine is not None and mine.path else ''
    if ref is not None and getattr(ref, 'ok', False):
        data_blocks += _reference_data(ref)
    doc = ("<!doctype html><html><head><meta charset='utf-8'>"
           "<meta name='viewport' content='width=device-width,initial-scale=1'></head><body>"
           "<script>window.__EX = " + examples + ";</script>\n" + data_blocks + page +
           "<script>function _h(){ var w=document.querySelector('.wrap')||document.body;"
           " parent.postMessage({elfBenchHeight: Math.ceil(w.getBoundingClientRect().height)}, '*'); }"
           " window.__syncH=_h; addEventListener('load', _h);"
           " new ResizeObserver(_h).observe(document.querySelector('.wrap')||document.body);</script>"
           "</body></html>")
    frame = 'elf-bench-frame'
    iframe = ('<iframe id="%s" srcdoc="%s" style="width:100%%;height:%dpx;border:0;border-radius:16px;display:block;'
              'background:#140d08" sandbox="allow-scripts allow-downloads" allow="clipboard-write" '
              'title="Elf Calculator workshop"></iframe>' % (frame, html.escape(doc, quote=True), height))
    resize = ("<script>addEventListener('message', function (e) { if (e.data && e.data.elfBenchHeight) {"
              " document.getElementById('%s').style.height = (e.data.elfBenchHeight + 8) + 'px'; } });</script>" % frame)
    return iframe + resize


def load_puzzles(data, name):
    """A puzzle file as a DataFrame, with starting_values and targets read as lists of ints."""
    import pandas as pd
    df = pd.read_csv(os.path.join(data, name))
    df['starting_values'] = df['starting_values'].apply(json.loads)
    df['targets'] = df['targets'].apply(json.loads)
    return df


def is_smooth(n, primes=SMALL_PRIMES):
    for p in primes:
        while n % p == 0:
            n //= p
        if n == 1:
            return True
    return n == 1


def features(start, targets, value_limit):
    nt = len(targets)
    lower_bound = len(set(targets) - set(start))                 # targets not already present
    smooth = sum(is_smooth(t) for t in targets) / nt if nt else 0.0
    pairs = list(itertools.combinations(range(min(nt, 26)), 2))
    shared = (sum(1 for i, j in pairs if gcd(targets[i], targets[j]) > 1) / len(pairs)) if pairs else 0.0
    return dict(nt=nt, max_start=max(start), value_limit=value_limit,
                log10_limit=math.log10(value_limit) if value_limit > 0 else 0.0,
                lower_bound=lower_bound, smooth=smooth, shared=shared)


def classify_tier(f):
    return 'easy' if f['value_limit'] < 100 else ('hard' if f['nt'] >= 20 else 'medium')


def classify_family(f):
    if f['max_start'] >= 100:
        return 'independent'      # exactly recoverable
    if f['value_limit'] < 100:
        return 'tiny'             # same as the easy tier
    if f['log10_limit'] < 13.5:
        return 'multiplicative'   # smaller value_limit
    if f['shared'] >= 0.54:
        return 'shared'
    return 'mixed'


def labels(puzzles):
    """Features and inferred labels of each puzzle, as a DataFrame."""
    import pandas as pd
    rows = []
    for r in puzzles.itertuples():
        f = features(r.starting_values, r.targets, r.value_limit)
        f.update(id=r.id, family=classify_family(f), tier=classify_tier(f))
        rows.append(f)
    return pd.DataFrame(rows)


def classifier_check(practice, scored):
    """The rules checked on the labelled practice puzzles, then the labels they give the scored set."""
    lab = labels(practice)
    n = len(practice)
    lb = int((lab['lower_bound'].values == practice['lower_bound'].values).sum())
    tier = int((lab['tier'].values == practice['design_tier'].values).sum())
    fam = int((lab['family'].values == practice['family'].values).sum())
    s = labels(scored)
    return '\n'.join([
        'practice check: lower_bound %d/%d, design_tier %d/%d, family %d/%d' % (lb, n, tier, n, fam, n),
        '(independent and tiny are exact; shared, multiplicative and mixed overlap on these features)',
        'scored families: %s' % s['family'].value_counts().to_dict(),
        'scored tiers:    %s' % s['tier'].value_counts().to_dict()])


def classifier_tables(practice, scored):
    """Two small tables: the rules checked on the labelled practice puzzles, then the labels they give the scored set,
    where the three families the rules cannot tell apart are grouped."""
    import pandas as pd
    lp, ls = labels(practice), labels(scored)
    n = len(practice)
    rows = [('tier', int((lp['tier'].values == practice['design_tier'].values).sum()), n),
            ('lower bound', int((lp['lower_bound'].values == practice['lower_bound'].values).sum()), n)]
    for fam in ('independent', 'tiny', 'multiplicative', 'shared', 'mixed'):
        truth = practice['family'].values == fam
        rows.append(('family ' + fam, int((truth & (lp['family'].values == fam)).sum()), int(truth.sum())))
    check = pd.DataFrame(rows, columns=['practice puzzles', 'right', 'of']).set_index('practice puzzles')
    other = 'shared, multiplicative or mixed'
    group = ls['family'].where(ls['family'].isin(['independent', 'tiny']), other)
    counts = ([('tier ' + t, int((ls['tier'] == t).sum())) for t in ('easy', 'medium', 'hard')] +
              [('family ' + f, int((group == f).sum())) for f in ('independent', 'tiny', other)])
    return check, pd.DataFrame(counts, columns=['scored puzzles', 'count']).set_index('scored puzzles')


EDA_COLORS = {'easy': '#9db8cc', 'medium': '#5b84a3', 'hard': '#2c4a63'}


def eda_figure(scored):
    """A figure of four panels on the scored puzzles, counts only (no puzzle on its own, no id): largest starting value,
    log10 of value_limit, starting values per puzzle, and the lower bound by inferred tier."""
    from collections import Counter
    from matplotlib.figure import Figure
    lab = labels(scored)
    fig = Figure(figsize=(10, 6.2), dpi=90)
    ax = fig.subplots(2, 2)
    color = EDA_COLORS['medium']

    def bars(a, values, title, xlabel):
        c = Counter(int(v) for v in values)
        a.bar(list(c), list(c.values()), width=0.8, color=color)
        a.set_title(title, fontsize=11, loc='left')
        a.set_xlabel(xlabel)
        a.set_ylabel('puzzles')

    ax[0, 0].hist([math.log10(max(1, v)) for v in lab['max_start']], bins=[x / 2 for x in range(0, 13)], color=color, rwidth=0.9)
    ax[0, 0].set_title('Largest starting value', fontsize=11, loc='left')
    ax[0, 0].set_xlabel('log10(largest starting value)')
    ax[0, 0].set_ylabel('puzzles')
    ax[0, 1].hist(lab['log10_limit'], bins=list(range(0, 19)), color=color, rwidth=0.9)
    ax[0, 1].set_title('Value limit', fontsize=11, loc='left')
    ax[0, 1].set_xlabel('log10(value_limit)')
    ax[0, 1].set_xticks(list(range(0, 19, 3)))
    ax[0, 1].set_ylabel('puzzles')
    bars(ax[1, 0], scored['starting_values'].apply(len), 'Starting values per puzzle', 'starting values')
    a = ax[1, 1]
    bottom = Counter()
    for tier in ('easy', 'medium', 'hard'):
        c = Counter(int(v) for v in lab.loc[lab['tier'] == tier, 'lower_bound'])
        xs = sorted(c)
        a.bar(xs, [c[x] for x in xs], bottom=[bottom[x] for x in xs], width=0.8, color=EDA_COLORS[tier],
              label='%s (%d)' % (tier, sum(c.values())))
        bottom.update(c)
    a.set_title('Lower bound by inferred tier', fontsize=11, loc='left')
    a.set_xlabel('lower bound (targets missing from the start)')
    a.set_ylabel('puzzles')
    a.legend(frameon=False, fontsize=9)
    for a in ax.flat:
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
        a.tick_params(labelsize=9)
    fig.tight_layout()
    return fig


def show_eda(scored):
    """Display eda_figure(scored) as a PNG picture of about 40 kB."""
    import base64
    import io
    from IPython.display import HTML, display
    buf = io.BytesIO()
    eda_figure(scored).savefig(buf, format='png', dpi=90)
    data = base64.b64encode(buf.getvalue()).decode('ascii')
    display(HTML('<img src="data:image/png;base64,%s" alt="Four bar charts of the scored puzzles: largest starting value, '
                 'value limit, starting values per puzzle, lower bound by inferred tier" '
                 'style="width:100%%;max-width:900px;height:auto;display:block">' % data))


def write_submission(puzzles, path='submission.csv'):
    """Write a submission with one elf_tools.solve_baseline program per puzzle, each checked by verify, then read
    the file back and check it again. Returns a short report: rows, total instruction count and SHA-256."""
    import csv
    import hashlib
    import elf_tools
    rows, total = [], 0
    for r in puzzles.itertuples():
        args = (r.starting_values, r.targets, r.value_limit)
        prog = elf_tools.solve_baseline(*args, registers=int(r.registers))
        total += elf_tools.verify(*args, int(r.registers), prog)['length']
        rows.append((r.id, json.dumps(prog, separators=(',', ':'))))
    tmp = path + '.tmp'
    _write_rows(tmp, rows)
    try:
        same = check_submission(tmp, puzzles) == total
    except Exception:
        os.remove(tmp)
        raise
    if not same:
        os.remove(tmp)
        raise ValueError('the file read back does not give the same total')
    os.replace(tmp, path)
    with open(path, 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return '%s: %d programs, all valid, %s instructions in total, sha256 %s' % (
        os.path.basename(path), len(rows), format(total, ','), sha)


def _write_rows(path, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['id', 'program'])
        w.writerows(rows)


def check_submission(path_or_df, puzzles):
    """Total score of a submission file, or ValueError at the first rule a program breaks."""
    import pandas as pd
    import elf_tools
    df = pd.read_csv(path_or_df) if isinstance(path_or_df, str) else path_or_df.copy()
    spec = {r.id: (r.starting_values, r.targets, r.value_limit) for r in puzzles.itertuples()}
    dup = int(df['id'].duplicated().sum())
    if dup:
        raise ValueError('%d duplicate ids' % dup)
    ids, need = set(df['id']), set(spec)
    if ids != need:
        raise ValueError('id mismatch: missing %d, extra %d' % (len(need - ids), len(ids - need)))

    def program(pid, p):
        if isinstance(p, list):
            return p
        if not isinstance(p, str):
            raise ValueError('%s: empty program cell' % pid)
        try:
            return elf_tools.parse_program_cell(p)       # read as the metric reads it
        except ValueError as e:
            raise ValueError('%s: %s' % (pid, e)) from None
    rows = ((pid, program(pid, p)) for pid, p in zip(df['id'], df['program']))
    return elf_tools.score_submission(rows, spec)


REFERENCE_PROGRAMS_NAME = 'nevska_programs.json'   # programs of the reference submission, by puzzle_key (support files)


class Reference:
    """The reference submission of this notebook, made by reference_submission: one program per puzzle of
    puzzles.csv, in its order. mode[id] is 'n' for a program by the author, read from nevska_programs.json and
    accepted by verify, and 'b' for solve_baseline (no program for the puzzle in the file, or one that verify
    rejects); rejected counts the programs of the file that verify rejects. ok is False when the file is not in the
    support files."""

    def __init__(self, puzzles, ok=False, asof='', order=(), programs=None, mode=None, rejected=0, unmatched=0):
        self.puzzles, self.ok, self.asof = puzzles, ok, asof
        self.order, self.programs, self.mode = list(order), programs or {}, mode or {}
        self.rejected, self.unmatched = rejected, unmatched
        self.total = sum(len(self.programs[pid]) for pid in self.order)
        self.submission_line = None

    def report(self):
        """A few lines: the date of the programs, the total, the puzzles by source and the rejected programs."""
        count = len(self.order)
        if not self.ok:
            return ('Reference submission: %s is not in the support files, so all %s get solve_baseline, %s in '
                    'total.' % (REFERENCE_PROGRAMS_NAME, _n(count, 'puzzle'), _n(self.total, 'instruction')))
        authored = sum(1 for pid in self.order if self.mode.get(pid) == 'n')
        when = ', programs of %s' % self.asof if self.asof else ''
        lines = ['Reference submission%s: %s, %s in total.' % (when, _n(count, 'puzzle'), _n(self.total, 'instruction')),
                 '  %s with a program by the author, %s with solve_baseline.' % (
                     _n(authored, 'puzzle'), _n(count - authored, 'puzzle')),
                 '  %s rejected by verify and replaced by solve_baseline.' % _n(self.rejected, 'program')]
        if self.unmatched:
            lines.append('  Keys of the file that match no puzzle of puzzles.csv: %s, ignored.' % format(self.unmatched, ','))
        return '\n'.join(lines)

    def write_outputs(self, out_dir='.'):
        """Write submission.csv in out_dir: the ids in the order of puzzles.csv, each program as compact JSON. The rows
        go to a temporary file read back by check_submission; the file is kept only when the total read back equals
        total. Returns submission_line, the line of write_submission: rows, total and SHA-256 of the file."""
        out_dir = out_dir or '.'
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, 'submission.csv')
        rows = [(pid, json.dumps(self.programs[pid], separators=(',', ':'))) for pid in self.order]
        tmp = path + '.tmp'
        _write_rows(tmp, rows)
        try:
            back = check_submission(tmp, self.puzzles)
        except Exception:
            os.remove(tmp)
            raise
        if back != self.total:
            os.remove(tmp)
            raise ValueError('submission.csv read back gives %s, not %s' % (
                _n(back, 'instruction'), format(self.total, ',')))
        os.replace(tmp, path)
        self.submission_line = '%s: %d programs, all valid, %s instructions in total, sha256 %s' % (
            os.path.basename(path), len(rows), format(self.total, ','), _sha256(path))
        return self.submission_line


def reference_submission(data, files):
    """The reference submission of this notebook. For each puzzle of puzzles.csv, in its order: its key (puzzle_key),
    the program of that key in nevska_programs.json of the support files (files), then elf_tools.verify. A puzzle
    without a program, or whose program verify rejects, gets elf_tools.solve_baseline. Returns a Reference; its ok is
    False when the file is not there (then every puzzle gets solve_baseline)."""
    import elf_tools
    puzzles = load_puzzles(data, 'puzzles.csv')
    path = os.path.join(files, REFERENCE_PROGRAMS_NAME) if files else ''
    found, asof, stored = False, '', {}
    if path and os.path.isfile(path):
        with open(path, encoding='utf-8') as f:
            doc = json.load(f)
        if not isinstance(doc, dict) or not isinstance(doc.get('programs'), dict):
            raise ValueError('%s: need an object with asof and programs' % REFERENCE_PROGRAMS_NAME)
        found, asof, stored = True, str(doc.get('asof') or ''), doc['programs']
    order, programs, mode, rejected, used = [], {}, {}, 0, set()
    for r in puzzles.itertuples():
        args, registers = (r.starting_values, r.targets, int(r.value_limit)), int(r.registers)
        key = puzzle_key(*args)
        prog = None
        mode[r.id] = 'b'
        if key in stored:
            used.add(key)
            try:
                cand = unpack_program(stored[key])
                elf_tools.verify(*args, registers, cand)
                elf_tools.parse_program_cell(json.dumps(cand, separators=(',', ':')))   # the cell the metric reads
                prog = cand
                mode[r.id] = 'n'
            except Exception:
                rejected += 1
        if prog is None:
            prog = elf_tools.solve_baseline(*args, registers=registers)
            elf_tools.verify(*args, registers, prog)
        order.append(r.id)
        programs[r.id] = prog
    return Reference(puzzles, found, asof, order, programs, mode, rejected, len(set(stored) - used))


def figures(*args, **kwargs):
    """Kept so that a copy of an older version of this notebook still runs: the static figures were removed."""
    print('The figures were removed from this version; the notebook now writes a baseline submission.csv.')


# ---------------------------------------------------------------- your own submission, in your copy of the notebook

class Mine:
    """Your submission, found by find_my_submission: its path (None when there is none), its rows in file order and
    what the check found, with the other submission files seen. With ref (a Reference), report() adds a line that
    compares your valid programs with the reference submission."""

    def __init__(self, puzzles, path=None, order=(), raw=None, dup=0, check=None, others=(), note='', unreadable=(),
                 ref=None):
        self.puzzles, self.path, self.order, self.raw, self.dup = puzzles, path, list(order), raw or {}, dup
        self.check = check or {}
        self.others, self.note, self.unreadable = list(others), note, list(unreadable)
        self.ref = ref

    def report(self):
        if not self.path:
            if self.unreadable:
                return 'Your submission: found but not readable (save it as a UTF-8 CSV with the columns id and program):\n' + \
                       '\n'.join('  %s: %s' % (_shown(p), e) for p, e in self.unreadable)
            return ('Your submission: none attached, so the workshop shows no file of yours. ' + self.note).strip()
        c = self.check
        lines = ['Your submission: %s, %s, %s%s' % (
            _shown(self.path), _n(len(self.order), 'program'), _n(c.get('total', 0), 'instruction'),
            ', valid' if c.get('valid') else ', NOT valid: %s' % c.get('first_error'))]
        if self.dup:
            lines.append('  %s (the first row of each id is kept)' % _n(self.dup, 'duplicate id'))
        if self.ref is not None:
            lines.append(self.against_reference(self.ref))
        for p, oc in self.others:
            lines.append('  also seen: %s (%s)' % (_shown(p), 'valid, %s instructions' % format(oc['total'], ',')
                                                  if oc.get('valid') else oc.get('first_error')))
        return '\n'.join(lines)

    def against_reference(self, ref):
        """The line that compares your file with the reference submission ref, puzzle by puzzle on the programs valid
        on both sides: yours shorter, equal or longer. Rejected or missing counts the puzzles where your file has no
        valid program."""
        lengths = self.check.get('lengths')
        if lengths is None:
            lengths = check_rows(self.order, self.raw, self.puzzles, self.dup)['lengths']
        shorter = equal = longer = lost = yours = 0
        for pid in ref.order:
            n = lengths.get(pid)
            if n is None:
                lost += 1
                continue
            yours += n
            theirs = len(ref.programs[pid])
            if n < theirs:
                shorter += 1
            elif n == theirs:
                equal += 1
            else:
                longer += 1
        return ('Against the reference submission: %s shorter, %s equal, %s longer, %s rejected or missing; yours %s '
                'instructions, reference %s.' % tuple(format(k, ',') for k in (shorter, equal, longer, lost, yours,
                                                                               ref.total)))


def _shown(path):
    """A path as the report shows it: relative to the input folder when it lies under it."""
    try:
        rel = os.path.relpath(path, INPUT_ROOT)
    except ValueError:
        return path
    return path if rel.startswith('..') else rel.replace('\\', '/')


def read_rows(path):
    """The id and program cells of a submission CSV, in file order: (order, raw, dup); the first row of an id wins."""
    with open(path, encoding='utf-8-sig', newline='') as f:
        r = csv.reader(f)
        head = [h.strip() for h in next(r, [])]
        if 'id' not in head or 'program' not in head:
            raise ValueError('%s: need the columns id and program' % path)
        i, j = head.index('id'), head.index('program')
        order, raw, dup = [], {}, 0
        for row in r:
            if not row or all(not x.strip() for x in row):
                continue
            pid = row[i].strip() if i < len(row) else ''
            if pid in raw:
                dup += 1
                continue
            order.append(pid)
            raw[pid] = row[j] if j < len(row) else ''
    return order, raw, dup


def check_rows(order, raw, puzzles, dup=0):
    """Each program read as the metric reads it, then checked with elf_tools.verify: total of the valid ones, count of
    rejected and missing puzzles, and the length of each valid program by id; a file with duplicate ids is not valid
    (the metric refuses it)."""
    import elf_tools
    spec = {r.id: (r.starting_values, r.targets, r.value_limit, int(r.registers)) for r in puzzles.itertuples()}
    total, bad, first, lengths = 0, 0, None, {}
    for pid in order:
        try:
            if pid not in spec:
                raise ValueError('not a puzzle of puzzles.csv')
            lengths[pid] = elf_tools.verify(*spec[pid], elf_tools.parse_program_cell(raw[pid]))['length']
            total += lengths[pid]
        except Exception as e:
            bad += 1
            first = first or '%s: %s' % (pid, e)
    missing = len(set(spec) - set(order))
    if dup and not first:
        first = _n(dup, 'duplicate id')
    if missing and not first:
        first = '%s without a program' % _n(missing, 'puzzle')
    return {'total': total, 'bad': bad, 'missing': missing, 'dup': dup,
            'valid': bad == 0 and missing == 0 and dup == 0, 'first_error': first, 'lengths': lengths}


def _same_dir(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def submission_files(root, skip, sample=None):
    """The CSV files under root whose first line has the columns id and program (or that start with a UTF-16 mark, to
    be reported as unreadable). Never a file of the competition or of this notebook's support files: the folders in
    skip, any folder that holds puzzles.csv, practice_puzzles.csv or santa_explorer.py (another copy of them), any
    folder under <root>/competitions, any file named sample_submission.csv and any copy of the sample file."""
    skip = [s for s in skip if s]
    competitions = os.path.join(root, 'competitions')
    sample_size = os.path.getsize(sample) if sample and os.path.exists(sample) else None
    sample_sha = None
    out = []
    for base, dirs, files in os.walk(root, followlinks=True):
        dirs.sort()
        if (any(_same_dir(base, s) for s in skip) or _same_dir(base, competitions)
                or {'puzzles.csv', 'practice_puzzles.csv', 'santa_explorer.py'} & set(files)):
            dirs[:] = []
            continue
        for fn in sorted(files):
            if not fn.lower().endswith('.csv') or fn.lower() == 'sample_submission.csv':
                continue
            path = os.path.join(base, fn)
            try:
                if sample_size is not None and os.path.getsize(path) == sample_size:
                    sample_sha = sample_sha or _sha256(sample)
                    if _sha256(path) == sample_sha:
                        continue
                with open(path, 'rb') as f:
                    first = f.readline()
            except OSError:
                continue
            if first[:2] in (b'\xff\xfe', b'\xfe\xff'):
                out.append(path)
                continue
            head = [h.strip().strip('"') for h in first.decode('utf-8', 'replace').lstrip('﻿').split(',')]
            if 'id' in head and 'program' in head:
                out.append(path)
    return out


def _is_competition_file(path, data, root):
    p = os.path.abspath(path)
    folder = os.path.dirname(p)
    return (os.path.basename(p).lower() == 'sample_submission.csv' or _same_dir(folder, data)
            or os.path.exists(os.path.join(folder, 'puzzles.csv'))
            or os.path.normcase(p).startswith(os.path.normcase(os.path.join(os.path.abspath(root), 'competitions') + os.sep))
            or (os.path.exists(os.path.join(data, 'sample_submission.csv'))
                and os.path.getsize(p) == os.path.getsize(os.path.join(data, 'sample_submission.csv'))
                and _sha256(p) == _sha256(os.path.join(data, 'sample_submission.csv'))))


def find_my_submission(data, files, my_file=None, root=None, ref=None):
    """Your submission, in your copy of this notebook. MY_FILE when given (a path, absolute or under the input
    folder, never a file of the competition); otherwise the submission CSV files attached as inputs, outside the
    competition data and this notebook's support files, and with several, the valid one with the lowest total (else
    the one with the fewest problems). Returns a Mine; its path is None when there is no file of yours. With ref (the
    Reference of this notebook), the report of a file of yours adds a line that compares it with the reference."""
    mine = _search_my_submission(data, files, my_file, root)
    mine.ref = ref
    return mine


def _search_my_submission(data, files, my_file=None, root=None):
    """The search of find_my_submission (see there), without the reference."""
    root = root or INPUT_ROOT
    puzzles = load_puzzles(data, 'puzzles.csv')
    if my_file:
        path = my_file if os.path.isabs(my_file) else os.path.join(root, my_file)
        if not os.path.isfile(path):
            raise FileNotFoundError('MY_FILE: no file %s' % path)
        if _is_competition_file(path, data, root):
            raise ValueError('MY_FILE: %s is a file of the competition, not your submission' % path)
        candidates = [path]
    else:
        candidates = (submission_files(root, [data, files], os.path.join(data, 'sample_submission.csv'))
                      if os.path.isdir(root) else [])
    if not candidates:
        return Mine(puzzles, note='To open yours here, attach it to your copy of this notebook (section Your '
                                  'submission in the workshop and in Output).')
    seen, unreadable = [], []
    for path in candidates:
        try:
            order, raw, dup = read_rows(path)
            seen.append((path, order, raw, dup, check_rows(order, raw, puzzles, dup)))
        except (OSError, ValueError, UnicodeDecodeError) as e:
            unreadable.append((path, str(e).split('\n')[0][:200]))
    seen = [s for s in seen if s[1]] or seen
    if not seen or not seen[0][1]:
        return Mine(puzzles, unreadable=unreadable + [(s[0], 'no program row') for s in seen])
    seen.sort(key=lambda s: (not s[4]['valid'], s[4]['bad'] + s[4]['missing'] + s[4]['dup'], s[4]['total']))
    path, order, raw, dup, check = seen[0]
    others = [(s[0], s[4]) for s in seen[1:]] + [(p, {'valid': False, 'first_error': 'not readable: %s' % e})
                                                 for p, e in unreadable]
    return Mine(puzzles, path, order, raw, dup, check, others)


def read_edit_lines(text):
    """The lines of the workshop's Your edits box, one '<id> <program as JSON>' per line (blank lines and lines
    starting with # are skipped): ({id: program}, errors)."""
    edits, errors = {}, []
    for n, line in enumerate((text or '').splitlines(), 1):
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        parts = s.split(None, 1)
        if len(parts) != 2:
            errors.append('line %d: need "<id> <program>"' % n)
            continue
        pid, cell = parts
        try:
            import elf_tools
            prog = elf_tools.parse_program_cell(cell)     # read as the metric reads a program cell
        except ValueError as e:
            errors.append('line %d (%s): %s' % (n, pid, e))
            continue
        if pid in edits:
            errors.append('line %d: %s appears twice' % (n, pid))
            continue
        edits[pid] = prog
    return edits, errors


def check_edits(text, puzzles):
    """The edited programs, each checked with elf_tools.verify: (edits, {id: length of the valid ones}, errors)."""
    import elf_tools
    edits, errors = read_edit_lines(text)
    spec = {r.id: (r.starting_values, r.targets, r.value_limit, int(r.registers)) for r in puzzles.itertuples()}
    lengths = {}
    for pid, prog in edits.items():
        try:
            if pid not in spec:
                raise ValueError('not a puzzle of puzzles.csv')
            lengths[pid] = elf_tools.verify(*spec[pid], prog)['length']
        except Exception as e:
            errors.append('%s: %s' % (pid, e))
    return edits, lengths, errors


def _old_length(mine, pid):
    """Length of your program for pid: None when your file has no row for it, -1 when its cell cannot be read."""
    import elf_tools
    if pid not in mine.raw:
        return None
    try:
        return len(elf_tools.parse_program_cell(mine.raw[pid]))
    except ValueError:
        return -1


def edit_report(text, puzzles, mine=None):
    """What write_edit would do with the lines pasted into EDITED_LINES."""
    if not (text or '').strip():
        return 'EDITED_LINES is empty: paste the lines of the workshop Your edits box, then run this cell again.'
    edits, lengths, errors = check_edits(text, puzzles)
    lines = ['%s: %d valid, %d rejected' % (_n(len(edits), 'edited program'), len(lengths), len(edits) - len(lengths))]
    if mine is not None and mine.path:
        old = {pid: _old_length(mine, pid) for pid in lengths}
        gain = sum(lengths[pid] - o for pid, o in old.items() if o is not None and o >= 0)
        line = 'against your file: %s' % _signed(gain, 'instruction')
        new = [pid for pid, o in old.items() if o is None]
        if new:
            line += '; %s for puzzles missing from your file (%s)' % (
                _n(len(new), 'new program'), _n(sum(lengths[pid] for pid in new), 'instruction'))
        lines.append(line)
    lines += ['  ' + e for e in errors[:20]]
    if len(errors) > 20:
        lines.append('  and %d more' % (len(errors) - 20))
    if lengths and not errors:
        lines.append('Set SAVE_EDIT = True in the next cell and run it to write %s.' % (
            EDITED_SUBMISSION_NAME if mine is not None and mine.path else EDITED_PROGRAMS_NAME))
    return '\n'.join(lines)


def write_edit(text, puzzles, mine=None, out_dir='.'):
    """Write the edits to the Output once every pasted line is valid. With your file attached: my_submission_edited.csv,
    your file with the edited programs in place (the other rows copied as they are), kept only if it reads back as an
    accepted submission. Without it: edited_programs.csv, the edited programs alone, to put into your own file. Never
    submission.csv, which stays the reference submission of this notebook."""
    edits, lengths, errors = check_edits(text, puzzles)
    if errors or not edits:
        return 'Nothing written. ' + (edit_report(text, puzzles, mine) if edits or errors else
                                       'EDITED_LINES is empty.')
    cell = lambda prog: json.dumps(prog, separators=(',', ':'))
    os.makedirs(out_dir, exist_ok=True)
    if mine is not None and mine.path:
        rows = [(pid, cell(edits[pid]) if pid in edits else mine.raw[pid]) for pid in mine.order]
        rows += [(pid, cell(edits[pid])) for pid in edits if pid not in mine.raw]
        path = os.path.join(out_dir, EDITED_SUBMISSION_NAME)
        tmp = path + '.tmp'
        _write_rows(tmp, rows)
        try:
            total = check_submission(tmp, puzzles)
        except ValueError as e:
            os.remove(tmp)
            return ('Nothing written: your file with these edits would not be accepted (%s). The workshop can still save '
                    'it with Download submission.csv.' % e)
        os.replace(tmp, path)
        return ('%s (Output): your file with %s, accepted by the check, %s in total. Save Version, then submit this '
                'file from the Output of that version.' % (EDITED_SUBMISSION_NAME, _n(len(edits), 'edited program'),
                                                           _n(total, 'instruction')))
    path = os.path.join(out_dir, EDITED_PROGRAMS_NAME)
    _write_rows(path, [(pid, cell(prog)) for pid, prog in edits.items()])
    return ('%s (Output): %s, all valid, to put into your own submission file (attach it to this copy to get your '
            'whole file with the edits).' % (EDITED_PROGRAMS_NAME, _n(len(edits), 'edited program')))


def _n(k, word):
    return '%s %s%s' % (format(k, ','), word, '' if k == 1 else 's')


def _signed(k, word):
    return '%s%s' % ('+' if k > 0 else '', _n(k, word)) if k != 0 else '0 %ss' % word


def examples_table(practice, files):
    """The five workshop examples rebuilt with solve_baseline and solve_naive, checked by verify."""
    import pandas as pd
    import elf_tools
    with open(os.path.join(files, 'examples.json'), encoding='utf-8') as f:
        ids = [e['id'] for e in json.load(f)]
    rows = []
    for pid in ids:
        r = practice[practice['id'] == pid].iloc[0]
        args = (r.starting_values, r.targets, r.value_limit)
        vo = elf_tools.verify(*args, 48, elf_tools.solve_baseline(*args))
        vn = elf_tools.verify(*args, 48, elf_tools.solve_naive(*args))
        rows.append({'id': pid, 'family': r['family'], 'targets': len(r.targets), 'lower_bound': r.lower_bound,
                     'solve_baseline': vo['length'], 'solve_naive': vn['length'], 'peak_live': vo['peak_live']})
    return pd.DataFrame(rows)
