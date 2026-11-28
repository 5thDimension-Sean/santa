"""Triwalk harness (uses public/goodpjw2008/triwalk.cpp, Apache-2.0 per its data) on chosen puzzles from our best programs plus
alternative lineages harvested from cached public banks. Every result is checked with merge_public.valid_len (two checkers).

usage: triwalk_run.py IDS.txt [secs=180] [jobs=110] [rel=0.08] [maxov=0.7] [maxlin=8] [best_repeat=2] [out=experiments/triwalk] [best=experiments/daily/2026-11-28-fetch2/merged.csv]
"""
import csv, glob, json, os, random, subprocess, sys, time, threading, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "public" / "goodpjw2008"))
import merge_public as M
from pfmt import encode, parse_results
csv.field_size_limit(1 << 28)
CFG = ["--cap 1 --T 0.2 --rb 0.6 --deep 0.1", "--cap 1 --T 0.2 --rb 0.85 --deep 0.4"]


def mids(p, prog):
    r = dict(enumerate(p.starts)); T = set(p.targets); out = set()
    for op, i, j, d in prog:
        a, b = r[i], r[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        r[d] = v
        if v not in T: out.add(v)
    return out


def harvest(puz, best, ids, rel, maxov, maxlin, files):
    cand = collections.defaultdict(dict)
    for f in files:
        try:
            with open(f, newline="", encoding="utf-8-sig") as fh:
                rd = csv.DictReader(fh)
                if not rd.fieldnames or "id" not in rd.fieldnames or "program" not in rd.fieldnames: continue
                for r in rd:
                    k = r["id"]
                    if k not in ids: continue
                    try: prog = json.loads(r["program"])
                    except Exception: continue
                    if not isinstance(prog, list) or len(prog) > len(best[k]) * (1 + rel) + 1: continue
                    cand[k].setdefault(json.dumps(prog), (len(prog), prog, f))
        except Exception: continue
    lin = {}
    for k in ids:
        reps = [mids(puz[k], best[k])]; lin[k] = []
        for L, prog, f in sorted(cand[k].values(), key=lambda x: x[0]):
            if M.valid_len(puz[k], prog) is None: continue
            m = mids(puz[k], prog)
            if m and all(len(m & r) / max(1, min(len(m), len(r))) < maxov for r in reps):
                reps.append(m); lin[k].append((L, prog, f))
                if len(lin[k]) >= maxlin: break
    return lin


def main():
    ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    o = dict(a.split("=") for a in sys.argv[2:])
    secs, jobs_n, rel, maxov, maxlin, rep = float(o.get("secs", 180)), int(o.get("jobs", 110)), float(o.get("rel", .08)), float(o.get("maxov", .7)), int(o.get("maxlin", 8)), int(o.get("best_repeat", 2))
    out = Path(o.get("out", ROOT / "experiments/triwalk")); out.mkdir(parents=True, exist_ok=True)
    puz = M.elf.load_puzzles(str(ROOT / "puzzles.csv"))
    bc = M.read_candidate(o.get("best", str(ROOT / "experiments/daily/2026-11-28-fetch2/merged.csv")), puz)
    best = {k: v[1] for k, v in bc[0].items()}
    files = sorted(set(glob.glob(str(ROOT / "experiments/daily/cache/**/*.csv"), recursive=True)) | set(glob.glob(os.path.expanduser("~/.tmp/ozertuu/*.csv"))) | set(glob.glob(os.path.expanduser("~/.tmp/ishan*/*.csv"))))
    t0 = time.time(); lin = harvest(puz, best, set(ids), rel, maxov, maxlin, files)
    print(f"{len(files)} files, lineages per puzzle: {sum(len(v) for v in lin.values())} total ({time.time()-t0:.0f}s)", flush=True)
    jobs = []
    for k in ids:
        for r in range(rep):
            for ci in range(len(CFG)): jobs.append((k, "best", len(best[k]), best[k], ci))
        for L, prog, f in lin[k]:
            for ci in range(len(CFG)): jobs.append((k, "lineage", L, prog, ci))
    random.Random(1).shuffle(jobs)
    lock = threading.Lock(); log = open(out / "runs.jsonl", "a"); stat = collections.Counter(); wins = {}
    def run(j):
        k, mode, n0, prog, ci = j
        seed = random.randrange(1, 10**9)
        try: r = subprocess.run(["nice", "-n", "10", str(ROOT / "experiments/triwalk/bin/triwalk"), "--time", str(secs), "--seed", str(seed)] + CFG[ci].split(), input=encode(puz[k], prog), capture_output=True, text=True, timeout=secs * 4 + 60)
        except subprocess.TimeoutExpired:
            stat["timeout"] += 1; return
        row = {"id": k, "mode": mode, "cfg": ci, "seed": seed, "start_len": n0, "best_len": len(best[k])}
        if r.returncode: stat["errors"] += 1; row["rc"] = r.returncode
        else:
            txt = "\n".join("R" + ln[1:] if ln.startswith("V ") else ln for ln in r.stdout.split("\n"))
            got = parse_results(txt).get(k)
            if got:
                n = M.valid_len(puz[k], got)
                if n is None: stat["invalid"] += 1; row["invalid"] = 1
                else:
                    row["n"] = n; stat["runs"] += 1
                    if n < n0: stat["lineage_or_best_gain"] += n0 - n
                    if n < len(best[k]):
                        with lock:
                            if k not in wins or n < wins[k][0]: wins[k] = (n, got)
                        row["saving"] = len(best[k]) - n
            else: stat["runs"] += 1; row["n"] = n0
        with lock: log.write(json.dumps({**row, **({"program": got} if row.get("saving") else {})}) + "\n"); log.flush()
    with ThreadPoolExecutor(jobs_n) as ex: list(ex.map(run, jobs))
    summary = {"jobs": len(jobs), "secs": secs, "stat": dict(stat), "puzzles_improved": len(wins), "saved": sum(len(best[k]) - w[0] for k, w in wins.items()),
               "wins": {k: [len(best[k]), w[0]] for k, w in wins.items()}, "wall_s": round(time.time() - t0)}
    for k, (n, prog) in wins.items(): (out / f"{k}-{n}.json").write_text(json.dumps(prog))
    (out / "summary.json").write_text(json.dumps(summary, indent=1)); print(json.dumps(summary))


if __name__ == "__main__":
    main()
