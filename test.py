"""
Inspect result DBs before merging.
    python scripts/check_dbs.py --dir merging/rings --expect_iters 400
Reports per file: runs, rows per run, step monotonicity, config; then cross-file problems:
overlapping (algo, seed), run_id collisions, config differences within an algorithm.
"""
import argparse, glob, os, sqlite3
from collections import defaultdict
import yaml


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        key = f"{p}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="merging/rings")
    ap.add_argument("--expect_iters", type=int, default=None)
    ap.add_argument("--metric", default="nash/nash_conv")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.dir, "*.db")))
    if not files:
        raise SystemExit(f"no .db files in {a.dir}")
    problems = []
    keys = defaultdict(list)      # (env, scenario, algo, seed) -> [files]
    ids = defaultdict(list)       # run_id -> [(file, algo, seed)]
    cfgs = defaultdict(list)      # algo -> [(file, flat cfg)]

    for f in files:
        name = os.path.basename(f)
        c = sqlite3.connect(f)
        runs = c.execute("SELECT run_id, env_type, scenario, algo_name, seed, cfg_json FROM runs ORDER BY run_id").fetchall()
        print(f"\n=== {name}  ({len(runs)} runs)")
        print(f"{'run_id':>6s} {'algo':16s} {'seed':>4s} {'rows':>6s} {'steps ok':>8s} {'snaps':>6s}")
        for rid, env, sc, algo, seed, cj in runs:
            rows = c.execute("SELECT global_step FROM metrics WHERE run_id=? AND metric=? ORDER BY id", (rid, a.metric)).fetchall()
            steps = [r[0] for r in rows]
            mono = all(b > x for x, b in zip(steps, steps[1:]))
            nsn = c.execute("SELECT COUNT(*) FROM policy_snapshots WHERE run_id=?", (rid,)).fetchone()[0]
            flag = ""
            if not rows:
                flag = "  <-- NO METRIC ROWS"
            elif not mono:
                flag = "  <-- STEPS NOT MONOTONE (appended twice?)"
            elif a.expect_iters and len(rows) != a.expect_iters:
                flag = f"  <-- expected {a.expect_iters}"
            if flag:
                problems.append(f"{name}: run {rid} ({algo}, seed {seed}): {flag.strip(' <-')}")
            print(f"{rid:6d} {algo:16s} {seed:4d} {len(rows):6d} {str(mono):>8s} {nsn:6d}{flag}")
            keys[(env, sc, algo, seed)].append(name)
            ids[rid].append((name, algo, seed))
            try:
                cfgs[algo].append((name, flat(yaml.safe_load(cj))))
            except Exception:
                pass
        c.close()

    print("\n=== cross-file checks")
    dup = {k: v for k, v in keys.items() if len(v) > 1}
    for k, v in dup.items():
        problems.append(f"same run in several files: {k[2]} seed {k[3]} -> {v}")
    coll = {r: v for r, v in ids.items() if len(v) > 1}
    print(f"run_id collisions across files: {len(coll)} ids "
          f"(harmless if you remap ids when merging; fatal if you copy rows by run_id)")
    for algo, lst in cfgs.items():
        base_name, base = lst[0]
        for name, cfg in lst[1:]:
            diff = {k: (base.get(k), cfg.get(k)) for k in set(base) | set(cfg)
                    if k != "seed" and base.get(k) != cfg.get(k)}
            if diff:
                problems.append(f"{algo}: config differs {base_name} vs {name}: {diff}")
    for algo in cfgs:
        seeds = sorted(k[3] for k in keys if k[2] == algo)
        print(f"{algo}: seeds {seeds}")

    print("\n=== PROBLEMS" if problems else "\n=== no problems found")
    for p in problems:
        print(" -", p)


if __name__ == "__main__":
    main()