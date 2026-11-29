"""Iterated triwalk: like triwalk_run.py but improved alternative lineages are fed back for further rounds.
Pinned to cores 0-19 inside the script (children inherit). Fixed budget in jobs (CPU-seconds = jobs * secs).

usage: triwalk_rounds.py IDS.txt [secs=180] [jobs=16] [budget_h=20.3] [out=experiments/triwalk-rounds] [seed=11]
Each round: one job per alternative lineage (config alternates per round) + one job from our best per puzzle (config alternates);
a lineage result replaces its lineage if shorter, or if equal length but different (keeps walking); a result shorter than our best
becomes the new best. Every result verified with merge_public.valid_len.
"""
import os
os.sched_setaffinity(0, set(range(20)))
import collections, json, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import triwalk_run as T
M, ROOT = T.M, T.ROOT
CFG = ["--rb 0.85 --deep 0.4 --pu0 0.02 --pu1 0.0005", "--rb 0.85 --deep 0.4 --pu0 0.02 --pu1 0.0005 --cycles 3"]
from pfmt import encode, parse_results


def main():
    ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    o = dict(a.split("=") for a in sys.argv[2:])
    secs, nj, budget_h, seed = float(o.get("secs", 180)), int(o.get("jobs", 16)), float(o.get("budget_h", 20.3)), int(o.get("seed", 11))
    assert nj <= 20
    out = Path(o.get("out", ROOT / "experiments/triwalk-rounds")); out.mkdir(parents=True, exist_ok=True)
    puz = M.elf.load_puzzles(str(ROOT / "puzzles.csv"))
    bc = M.read_candidate(o.get("best", str(ROOT / "experiments/daily/2026-11-28-triwalk/merged.csv")), puz)
    best = {k: v[1] for k, v in bc[0].items()}; start_len = {k: len(best[k]) for k in ids}
    import glob
    files = sorted(set(glob.glob(str(ROOT / "experiments/daily/cache/**/*.csv"), recursive=True)) | set(glob.glob(os.path.expanduser("~/.tmp/ozertuu/*.csv"))) | set(glob.glob(os.path.expanduser("~/.tmp/ishan*/*.csv"))))
    lin = T.harvest(puz, best, set(ids), .08, .7, int(o.get("maxlin", 2)), files)
    pool = {k: [[L, prog] for L, prog, f in lin[k]] for k in ids}
    max_jobs = int(budget_h * 3600 / secs); done = 0; lock = threading.Lock(); log = open(out / "runs.jsonl", "a"); rng = random.Random(seed)
    stat = collections.Counter(); rnd = 0
    deadline = time.time() + float(o.get("wall_s", 1800))
    def run(j):
        k, mode, idx, prog, ci = j
        if time.time() + secs > deadline + 5: return
        sd = rng.randrange(1, 10**9)
        r = subprocess.run(["nice", "-n", "19", str(ROOT / "experiments/triwalk/bin/triwalk"), "--time", str(secs), "--seed", str(sd)] + CFG[ci].split(), input=encode(puz[k], prog), capture_output=True, text=True, timeout=secs * 4 + 60)
        row = {"round": rnd, "id": k, "mode": mode, "cfg": ci, "start_len": len(prog), "best_len": len(best[k])}
        if r.returncode: stat["errors"] += 1; row["rc"] = r.returncode
        else:
            txt = "\n".join("R" + ln[1:] if ln.startswith("V ") else ln for ln in r.stdout.split("\n"))
            got = parse_results(txt).get(k)
            n = M.valid_len(puz[k], got) if got else len(prog)
            if got and n is None: stat["invalid"] += 1; row["invalid"] = 1
            else:
                got = got or prog; row["n"] = n
                with lock:
                    if mode == "lineage" and (n < pool[k][idx][0] or (n == pool[k][idx][0] and got != pool[k][idx][1])):
                        if n < pool[k][idx][0]: stat["lineage_gain"] += pool[k][idx][0] - n
                        pool[k][idx] = [n, got]
                    if n < len(best[k]):
                        row["saving"] = len(best[k]) - n; row["program"] = got; best[k] = got
                    elif mode == "best" and n == len(best[k]) and got != best[k]: best[k] = got
        with lock: log.write(json.dumps(row) + "\n"); log.flush()
    t0 = time.time()
    while done < max_jobs and time.time() < deadline:
        rnd += 1; jobs = []
        for k in ids:
            jobs.append((k, "best", -1, best[k], rnd % 2))
            for i, (L, prog) in enumerate(pool[k]): jobs.append((k, "lineage", i, prog, rnd % 2))
        rng.shuffle(jobs); jobs = jobs[:max_jobs - done]; done += len(jobs)
        with ThreadPoolExecutor(nj) as ex: list(ex.map(run, jobs))
        gaps = sorted(min([L for L, _ in pool[k]] or [999]) - len(best[k]) for k in ids)
        print(f"round {rnd}: jobs {done}/{max_jobs} wall {time.time()-t0:.0f}s saved_so_far {sum(start_len[k]-len(best[k]) for k in ids)} puzzles {sum(len(best[k])<start_len[k] for k in ids)} "
              f"lineage_gain {stat['lineage_gain']} gaps {gaps}", flush=True)
    wins = {k: [start_len[k], len(best[k])] for k in ids if len(best[k]) < start_len[k]}
    for k in wins: (out / f"{k}-{len(best[k])}.json").write_text(json.dumps(best[k]))
    summary = {"jobs": done, "secs": secs, "stat": dict(stat), "puzzles_improved": len(wins), "saved": sum(a - b for a, b in wins.values()), "wins": wins, "rounds": rnd, "wall_s": round(time.time() - t0)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1)); print(json.dumps(summary))


if __name__ == "__main__":
    main()
