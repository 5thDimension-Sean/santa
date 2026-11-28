"""Daily public-frontier merge: pull top public notebooks/datasets, replay with two checkers, merge best per puzzle, record provenance.

Never writes submission.csv. Output: experiments/daily/YYYY-MM-DD/{merged.csv, merged.sources.csv, report.json}.

usage: merge_public.py [--fetch] [--max-kernels 30] [--baseline submission.csv] [--extra PATH[=LICENSE]]... [--out DIR]
  --fetch   list santa-2026 notebooks (scoreDescending + dateRun) with the kaggle CLI, download new outputs and the
            datasets they use into experiments/daily/cache/, with each source's declared licence.
  Candidates are every id,program CSV found in the cache plus --extra files. A row only counts if both checkers agree it is valid.
"""
import argparse, csv, datetime, json, subprocess, sys
from pathlib import Path
csv.field_size_limit(1 << 28)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "public" / "goodpjw2008"))
import elf  # noqa: E402  (checker 1: public/goodpjw2008/elf.replay)


def replay2(p, prog):
    """Checker 2, written independently of elf.replay: returns length or raises."""
    regs = dict(enumerate(p.starts)); seen = set(p.starts)
    for ins in prog:
        op, i, j, d = ins
        if not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < p.registers for x in (i, j, d)): raise ValueError("reg")
        if i not in regs or j not in regs: raise ValueError("empty")
        a, b = regs[i], regs[j]
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        elif op == "/":
            if b == 0 or a % b: raise ValueError("div")
            v = a // b
        else: raise ValueError("op")
        if v < 1 or v > p.limit: raise ValueError("range")
        regs[d] = v; seen.add(v)
    if not set(p.targets) <= seen: raise ValueError("targets")
    return len(prog)


def valid_len(p, prog):
    try:
        if not isinstance(prog, list) or len(prog.__repr__()) > 131072 * 2: return None
        n1 = elf.replay(p, prog); n2 = replay2(p, prog)
        return n1 if n1 == n2 else None
    except Exception:
        return None


def read_candidate(path, puzzles):
    """Per-puzzle validated programs from an id,program CSV: {id: (len, prog)}; plus counts."""
    out, bad, rows = {}, 0, 0
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rd = csv.DictReader(f)
            if not rd.fieldnames or "id" not in rd.fieldnames or "program" not in rd.fieldnames: return None
            for r in rd:
                rows += 1
                k = r.get("id")
                if k not in puzzles: bad += 1; continue
                try: prog = json.loads(r["program"])
                except Exception: bad += 1; continue
                n = valid_len(puzzles[k], prog)
                if n is None: bad += 1; continue
                if k not in out or n < out[k][0]: out[k] = (n, prog)
    except Exception:
        return None
    return out, rows, bad


def kaggle(*args, timeout=600):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def fetch(cache, max_kernels, max_datasets=40):
    """Download new santa-2026 notebook outputs and their datasets. Returns {csv path: license note}."""
    cache.mkdir(parents=True, exist_ok=True)
    state_path = cache / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    refs = {}
    for sort in ("scoreDescending", "dateRun", "voteCount"):
        rc, out, err = kaggle("kernels", "list", "--competition", "santa-2026", "--sort-by", sort, "--page-size", "100", "--output-type", "data", "--csv")
        if rc: print("kernels list failed:", sort, err[-200:]); continue
        lines = out.splitlines()
        lines = lines[next((i for i, l in enumerate(lines) if l.startswith("ref,")), 0):]
        for r in csv.DictReader(lines):
            refs.setdefault(r["ref"], r)
    print(f"{len(refs)} candidate notebooks")
    licences = {}
    for n, (ref, row) in enumerate(refs.items()):
        if n >= max_kernels: break
        key = "k:" + ref; stamp = row.get("lastRunTime") or row.get("title", "")
        d = cache / "kernels" / ref.replace("/", "__")
        if state.get(key) != stamp:
            d.mkdir(parents=True, exist_ok=True)
            rc, out, err = kaggle("kernels", "output", ref, "-p", str(d))
            kaggle("kernels", "pull", ref, "-p", str(d), "-m")
            if rc: print("  output failed", ref, err[-120:]); continue
            state[key] = stamp
        meta = d / "kernel-metadata.json"
        lic = "kaggle notebook default (Apache-2.0 unless stated)"
        if meta.exists():
            m = json.loads(meta.read_text())
            for ds in m.get("dataset_sources", []):
                dd = cache / "datasets" / ds.replace("/", "__")
                if state.get("d:" + ds) is None:
                    dd.mkdir(parents=True, exist_ok=True)
                    rc, _, err = kaggle("datasets", "download", ds, "-p", str(dd), "--unzip")
                    kaggle("datasets", "metadata", ds, "-p", str(dd))
                    if rc: print("  dataset failed", ds, err[-120:]); continue
                    state["d:" + ds] = "ok"
                dm = dd / "dataset-metadata.json"
                dlic = "unknown"
                if dm.exists():
                    try: dlic = ",".join(x.get("name", "?") for x in json.loads(dm.read_text()).get("info", json.loads(dm.read_text())).get("licenses", [])) or "unknown"
                    except Exception: pass
                for c in dd.rglob("*.csv"): licences[str(c)] = f"dataset {ds}: {dlic}"
        for c in d.rglob("*.csv"): licences[str(c)] = f"notebook {ref}: {lic}"
        state_path.write_text(json.dumps(state, indent=1))
    rc, out, err = kaggle("datasets", "list", "--search", "santa-2026", "--sort-by", "updated", "--page-size", "50", "--csv")
    if rc: print("datasets list failed", err[-200:]); out = ""
    lines = out.splitlines(); lines = lines[next((i for i, l in enumerate(lines) if l.startswith("ref,")), 0):]
    for n, row in enumerate(csv.DictReader(lines)):
        if n >= max_datasets: break
        ds, key = row["ref"], "d:" + row["ref"]; dd = cache / "datasets" / ds.replace("/", "__")
        if state.get(key) != row["lastUpdated"]:
            dd.mkdir(parents=True, exist_ok=True)
            rc, _, err = kaggle("datasets", "download", ds, "-p", str(dd), "--unzip")
            kaggle("datasets", "metadata", ds, "-p", str(dd))
            if rc: print("  dataset failed", ds, err[-120:]); continue
            state[key] = row["lastUpdated"]; state_path.write_text(json.dumps(state, indent=1))
        dlic = "unknown"; dm = dd / "dataset-metadata.json"
        if dm.exists():
            try:
                j = json.loads(dm.read_text()); j = j.get("info", j)
                dlic = ",".join(x.get("name", "?") for x in j.get("licenses", [])) or "unknown"
            except Exception: pass
        for c in dd.rglob("*.csv"):
            if c.name != "sources.csv": licences[str(c)] = f"dataset {ds}: {dlic}"
    return licences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true"); ap.add_argument("--max-kernels", type=int, default=30)
    ap.add_argument("--baseline", default="submission.csv"); ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "experiments" / "daily" / datetime.date.today().isoformat()
    out.mkdir(parents=True, exist_ok=True)
    puzzles = elf.load_puzzles(str(ROOT / "puzzles.csv"))
    sources = {}
    if a.fetch: sources.update(fetch(ROOT / "experiments" / "daily" / "cache", a.max_kernels))
    for e in a.extra:
        path, _, lic = e.partition("="); sources[path] = lic or "unspecified"
    base = read_candidate(a.baseline, puzzles)
    if base is None or len(base[0]) != len(puzzles) or base[2]: sys.exit("baseline invalid or incomplete")
    best = dict(base[0]); origin = {k: (a.baseline, "baseline") for k in best}
    report = {"baseline": sum(v[0] for v in best.values()), "sources": []}
    seen = set()
    for path, lic in sources.items():
        rc = read_candidate(path, puzzles)
        if rc is None: continue
        cand, rows, bad = rc
        sig = hash(tuple(sorted((k, v[0]) for k, v in cand.items())))
        if sig in seen: continue
        seen.add(sig)
        gain = better = 0
        for k, (n, prog) in cand.items():
            if n < best[k][0]: gain += best[k][0] - n; better += 1; best[k] = (n, prog); origin[k] = (path, lic)
        report["sources"].append({"path": path, "licence": lic, "rows": rows, "invalid_rows": bad, "puzzles": len(cand),
                                  "total_if_complete": sum(v[0] for v in cand.values()) if len(cand) == len(puzzles) else None,
                                  "wins": better, "saved": gain})
    with open(out / "merged.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for k in puzzles: w.writerow([k, json.dumps(best[k][1], separators=(",", ":"))])
    with open(out / "merged.sources.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "instructions", "origin", "licence"])
        for k in puzzles: w.writerow([k, best[k][0], *origin[k]])
    chk = read_candidate(out / "merged.csv", puzzles)
    total = sum(v[0] for v in chk[0].values())
    assert len(chk[0]) == 1000 and chk[2] == 0 and total == sum(v[0] for v in best.values())
    report["merged"] = total; report["saved_vs_baseline"] = report["baseline"] - total
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}))
    for s in report["sources"]:
        print(f"  {s['path'][-60:]:60s} complete={s['total_if_complete']} invalid={s['invalid_rows']} wins={s['wins']} saved={s['saved']}  [{s['licence'][:50]}]")


if __name__ == "__main__":
    main()
