import sqlite3, numpy as np, sys
db = sys.argv[1] if len(sys.argv) > 1 else "outputs/RingMain2/results.db"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 20
c = sqlite3.connect(db)

def ser(rid, m):
    return np.array([r[0] for r in c.execute(
        "SELECT value FROM metrics WHERE run_id=? AND metric=? ORDER BY id", (rid, m))])

mets = ["nash/nash_conv", "diag/eps_c", "diag/eps_c_gap", "diag/eps_target",
        "diag/eps_a", "loss/entropy"]
acc = {m: [] for m in mets}
for (rid,) in c.execute("SELECT run_id FROM runs WHERE algo_name='deep_ed_safe'").fetchall():
    ph = ser(rid, "env/phase")
    chg = [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]][1:]   # skip first phase
    for m in mets:
        x = ser(rid, m)
        if len(x) == 0:
            continue
        for i in chg:
            if i + K <= len(x):
                acc[m].append(x[i:i + K])

print("iterations after a switch:", *range(K))
for m in mets:
    if acc[m]:
        print(f"{m:16s}", np.round(np.mean(acc[m], 0), 3))
    else:
        print(f"{m:16s} (not logged)")
print("\nphases averaged per metric:", {m: len(v) for m, v in acc.items()})
