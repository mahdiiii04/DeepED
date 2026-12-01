"""
Ring-game sweeps: measured NashConv, learned-vs-environment diagnostics, and the bound rebuilt from measured values.

    python scripts/plot_ring_sweeps.py --out_dir outputs/ring_plots
    python scripts/plot_ring_sweeps.py --sweep_root outputs/RingSweep2 --base_db outputs/RingMain2/results.db

Figures
  ring_sweeps_{n2|n1}   NashConv^2 (or NashConv) vs each knob, RingMain as base point
  ring_oracle_vs_learned  learned quantity next to its exact environment counterpart, per sweep
  ring_bound            share of each bound term and bound vs measured floor
Metrics missing from older DBs are skipped (panel marked "no data").
"""
import argparse, csv, glob, sqlite3
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring_env_refs import env_refs

ALGO = "deep_ed_safe"
N_AGENTS = 2

SWEEPS = {   # name: (cfg param, label, log-x, plot against 1/x)
    "phase":   ("env.kwargs.phase_length", "Phase length $L$", True, True),
    "qnoise":  ("loss.q_noise", "Critic noise $\\sigma$", False, False),
    "actorlr": ("train.actor_lr", "Actor learning rate", True, False),
    "alpha":   ("loss.alpha", "Step size $\\alpha$", True, False),
}

MEAN_DIAG = ["diag/eps_a", "diag/eps_c", "diag/eps_c_avg", "diag/eps_c_gap", "diag/eps_c_gap_avg",
             "diag/eps_c_gap_mean", "diag/critic_range", "diag/true_q_range", "diag/step_cond_true",
             "diag/eps_target", "diag/eps_a_true", "diag/lambda", "diag/lambda_oracle",
             "diag/pot_gain_critic_target", "diag/pot_gain_true_target", "diag/sum_phi2",
             "diag/clamp_frac"]

ROWS = [
    ("Critic error $\\epsilon_c$", [("diag/eps_c", "sup, live Q", "#D55E00"),
                                    ("diag/eps_c_avg", "sup, avg-policy Q", "#E69F00")], True),
    ("Action range $B$", [("diag/critic_range", "critic (learned)", "#D55E00"),
                          ("B_eq", "exact, equilibrium policy", "#000000"),
                          ("B_unif", "exact, uniform policy", "#666666")], False),
    ("Change rate $\\nu$", [("nu", "logged $V_T$/steps", "#D55E00"),
                            ("nu_exact", "exact, env tables", "#000000"),
                            ("nu_theory", "scale$\\cdot v/L$", "#666666")], True),
    ("Concentrability $\\Lambda$", [("diag/lambda", "measured", "#D55E00")], False),
    ("Step condition", [("step_cond_ref", "$\\alpha(M-1)B_{eq}$", "#0072B2")], False),
    ("Actor lag $\\epsilon_a$", [("diag/eps_a", "measured", "#0072B2")], True),
]
TERMS = [("T_init", "initialization", "#999999"), ("T_change", "exogenous change", "#D55E00"),
         ("T_actor", "actor", "#0072B2"), ("T_critic", "critic", "#009E73"),
         ("T_simult", "simultaneity", "#CC79A7")]


# ------------------------------------------------------------------ data
def dig(cfg, dotted, default=None):
    for k in dotted.split("."):
        if not isinstance(cfg, dict) or k not in cfg:
            return default
        cfg = cfg[k]
    return cfg


def series(conn, run_id, metric):
    rows = conn.execute("SELECT global_step, value FROM metrics WHERE run_id=? AND metric=? ORDER BY id",
                        (run_id, metric)).fetchall()
    if not rows:
        return np.array([]), np.array([])
    s, v = zip(*rows)
    return np.array(s, float), np.array(v, float)


def bound_terms(st):
    """Theorem-1 right-hand side from measured quantities (phase means; the theorem uses sups)."""
    N, g, M, Rmax = N_AGENTS, st["gamma"], st["M"], st["Rmax"]
    CR = max(1.0, Rmax)
    al = st["alpha"]
    a_lo, a_hi = st.get("diag/alpha_min", al), st.get("diag/alpha_max", al)
    eps_a = st.get("diag/eps_a")
    eps_c = next((st[k] for k in ("diag/eps_c_gap_avg", "diag/eps_c_avg", "diag/eps_c") if k in st), None)
    B, lam = st.get("diag/critic_range"), st.get("diag/lambda")
    if any(x is None for x in (eps_a, eps_c, B, lam)):
        return {}
    T = st["n_iters"]
    nu_it = st["V_T_total"] / T
    kappa = Rmax * (1 + g) / (1 - g) ** 3
    raw = dict(T_init=4 * N * Rmax / ((1 - g) * T),
               T_change=2 * N * CR * nu_it / (1 - g) ** 2,
               T_actor=N * Rmax * eps_a / (1 - g) ** 2,
               T_critic=4 * a_hi * N * M * Rmax * eps_c / (1 - g) ** 2,
               T_simult=2 * kappa * N * (N - 1) * (M - 1) ** 2 * B ** 2 * a_hi ** 2)
    pref = lam * N / (a_lo * (1 - g))
    out = {k: pref * v for k, v in raw.items()}
    out["RHS"] = sum(out.values())
    return out


def run_stats(conn, run_id, cfg):
    steps, nc = series(conn, run_id, "nash/nash_conv")
    _, ph = series(conn, run_id, "env/phase")
    if len(nc) == 0:
        return None
    if np.any(np.diff(steps) <= 0):
        print(f"  [warn] run {run_id}: repeated/unsorted steps (DB appended twice?)")
    n = len(nc)
    chg = [i for i in range(1, min(n, len(ph))) if ph[i] != ph[i - 1]]
    sl = slice(chg[0] if chg else int(0.2 * n), n)          # skip the first phase
    kw = dig(cfg, "env.kwargs", {}) or {}
    num_envs = dig(cfg, "collector.frames_per_batch") // dig(cfg, "env.max_steps")
    v, sc, L = float(kw.get("v", 1.0)), float(kw.get("payoff_scale", 1.0)), float(kw.get("phase_length", 2000))
    out = dict(n2=float(np.mean(nc[sl] ** 2)), n1=float(np.mean(nc[sl])), n_phases=len(chg), n_iters=n,
               gamma=float(dig(cfg, "loss.gamma")), alpha=float(dig(cfg, "loss.alpha")),
               M=int(kw.get("n_actions", 3)), Rmax=sc * v, nu_theory=sc * v / L)
    for m in MEAN_DIAG:
        _, x = series(conn, run_id, m)
        if len(x):
            out[m] = float(np.mean(x[sl]))
    for m, f in (("diag/alpha_min", np.min), ("diag/alpha_max", np.max)):
        _, x = series(conn, run_id, m)
        if len(x):
            out[m] = float(f(x[sl]))
    _, vt = series(conn, run_id, "env/V_T")
    if len(vt) and steps[-1] > 0:
        out["V_T_total"] = float(vt[-1])
        out["nu"] = float(vt[-1] / (steps[-1] / num_envs))      # per env step, same unit as nu_theory
    else:
        out["V_T_total"] = 0.0
    refs = env_refs(kw, out["gamma"], ph[:n], sl.start, dig(cfg, "env.max_steps"))
    out.update(refs)
    out["V_T_logged"] = out["V_T_total"]
    out["V_T_total"] = refs["V_T_exact"]                       # bound now uses the exact budget
    out["step_cond_ref"] = out["alpha"] * (out["M"] - 1) * refs["B_eq"]
    out["n1_over_frozen"] = out["n1"] / refs["n1_frozen"]
    out["tau_eff"] = out["n1"] * L / refs["spike_mean"]       # effective recovery time, env steps
    out.update(bound_terms(out))
    return out


def load_db(db, param):
    res = {}
    conn = sqlite3.connect(db)
    for run_id, seed, cj in conn.execute("SELECT run_id, seed, cfg_json FROM runs WHERE algo_name=?", (ALGO,)):
        cfg = yaml.safe_load(cj)
        x = float(dig(cfg, param))
        st = run_stats(conn, run_id, cfg)
        if st:
            res.setdefault(x, {})[int(seed)] = st
    conn.close()
    return res


def collect(name, base_db, root, all_seeds):
    param = SWEEPS[name][0]
    base = load_db(base_db, param)
    if not base:
        raise SystemExit(f"no {ALGO} runs in {base_db}")
    bx, bs = next(iter(base.items()))
    groups = {bx: bs}
    for db in sorted(glob.glob(f"{root}_{name}_*/results.db")):
        for x, s in load_db(db, param).items():
            if x in groups:
                print(f"  [warn] {name}: setting {x} found twice, merging seeds")
                groups[x].update(s)
            else:
                groups[x] = s
    if not all_seeds:
        common = set.intersection(*[set(s) for s in groups.values()])
        groups = {x: {k: v for k, v in s.items() if k in common} for x, s in groups.items()}
    return groups, bx


def boot_ci(x, n_boot=5000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    m = np.random.default_rng(0).choice(x, (n_boot, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(groups, key):
    xs = sorted(groups)
    mean, lo, hi, n = [], [], [], []
    for x in xs:
        vals = [s[key] for s in groups[x].values() if key in s and np.isfinite(s[key])]
        if not vals:
            mean.append(np.nan); lo.append(np.nan); hi.append(np.nan); n.append(0); continue
        l, h = boot_ci(vals)
        mean.append(np.mean(vals)); lo.append(l); hi.append(h); n.append(len(vals))
    return xs, np.array(mean), np.array(lo), np.array(hi), n


def xaxis(name, xs):
    _, label, logx, inv = SWEEPS[name]
    X = np.array([1.0 / x for x in xs]) if inv else np.array(xs, float)
    return X, ("$1/L$ (change rate)" if inv else label), (logx and not inv)


def save(fig, out, stem):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ figures
def fig_main(groups_all, bases, out, key, ylab):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    rows = []
    for ax, name in zip(axes.ravel(), SWEEPS):
        groups, bx = groups_all[name], bases[name]
        xs, m, lo, hi, n = summarize(groups, key)
        X, xl, logx = xaxis(name, xs)
        o = np.argsort(X)
        ax.fill_between(X[o], lo[o], hi[o], alpha=0.2, color="#0072B2")
        ax.plot(X[o], m[o], "-o", color="#0072B2", lw=2)
        ib = xs.index(bx)
        ax.plot(X[ib], m[ib], "*", ms=16, color="#D55E00", zorder=5, label="base (RingMain)")
        if SWEEPS[name][3] and len(xs) >= 3:
            p = np.polyfit(X, m, 1)
            r2 = 1 - np.sum((m - np.polyval(p, X)) ** 2) / np.sum((m - m.mean()) ** 2)
            xx = np.linspace(X.min(), X.max(), 50)
            ax.plot(xx, np.polyval(p, xx), "--", color="gray", label=f"linear fit, $R^2$={r2:.2f}")
            print(f"{name}: linear fit in 1/L  R^2 = {r2:.3f}")
        ax.set_xlabel(xl); ax.set_ylabel(ylab)
        if logx:
            ax.set_xscale("log")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        for x, mm, l, h, nn in zip(xs, m, lo, hi, n):
            rows.append(dict(sweep=name, x=x, n_seeds=nn, mean=mm, ci_lo=l, ci_hi=h, metric=key))
    save(fig, out, f"ring_sweeps_{key}")
    return rows


def fig_oracle(groups_all, out):
    fig, axes = plt.subplots(len(ROWS), len(SWEEPS), figsize=(4.2 * len(SWEEPS), 2.9 * len(ROWS)))
    for r, (title, items, logy) in enumerate(ROWS):
        for c, name in enumerate(SWEEPS):
            ax = axes[r, c]
            drew = False
            for key, lab, col in items:
                xs, m, lo, hi, _ = summarize(groups_all[name], key)
                if np.all(np.isnan(m)):
                    continue
                X, xl, logx = xaxis(name, xs)
                o = np.argsort(X)
                ls = "--" if col == "#000000" else "-"
                ax.plot(X[o], m[o], ls, marker="o", ms=4, color=col, label=lab)
                ax.fill_between(X[o], lo[o], hi[o], color=col, alpha=0.12)
                drew = True
            if not drew:
                ax.text(0.5, 0.5, "no data\n(metric not logged)", ha="center", va="center",
                        transform=ax.transAxes, color="gray")
            if r == 0:
                ax.set_title(SWEEPS[name][1], fontsize=10)
            if c == 0:
                ax.set_ylabel(title, fontsize=9)
            if logy and drew:
                ax.set_yscale("log")
            if r == len(ROWS) - 1:
                ax.set_xlabel(xaxis(name, [1.0])[1], fontsize=9)
            _, _, logx = xaxis(name, [1.0])
            if logx:
                ax.set_xscale("log")
            ax.grid(alpha=0.3)
            if drew:
                ax.legend(fontsize=6)
    save(fig, out, "ring_oracle_vs_learned")


def fig_bound(groups_all, out):
    fig, axes = plt.subplots(2, len(SWEEPS), figsize=(4.4 * len(SWEEPS), 7))
    for c, name in enumerate(SWEEPS):
        groups = groups_all[name]
        xs = sorted(groups)
        X, xl, logx = xaxis(name, xs)
        o = np.argsort(X)
        ax = axes[0, c]
        means = np.array([[np.nanmean([s.get(k, np.nan) for s in groups[x].values()]) for k, _, _ in TERMS] for x in xs])
        if np.all(np.isnan(means)):
            ax.text(0.5, 0.5, "no data\n(need new diagnostics\nand alpha_min/max)", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
        else:
            share = means / np.nansum(means, axis=1, keepdims=True)
            bottom = np.zeros(len(xs))
            """for j, (_, lab, col) in enumerate(TERMS):
                ax.bar(range(len(xs)), share[o, j], bottom=bottom[o] if False else None, color=col, label=lab) if False else None"""
            bottom = np.zeros(len(xs))
            for j, (_, lab, col) in enumerate(TERMS):
                ax.bar(range(len(xs)), share[o, j], bottom=bottom, color=col, label=lab if c == 0 else None)
                bottom += share[o, j]
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([f"{X[i]:.3g}" for i in o], rotation=45, fontsize=7)
        ax.set_title(SWEEPS[name][1], fontsize=10)
        ax.set_ylabel("share of bound" if c == 0 else "")
        ax.set_xlabel(xl, fontsize=9)
        if c == 0:
            ax.legend(fontsize=6)
        ax = axes[1, c]
        _, m, lo, hi, _ = summarize(groups, "n2")
        _, rhs, _, _, _ = summarize(groups, "RHS")
        ax.plot(X[o], m[o], "-o", color="#0072B2", label="measured NashConv$^2$")
        if not np.all(np.isnan(rhs)):
            ax.plot(X[o], rhs[o], "-s", color="#D55E00", label="bound RHS (measured inputs)")
            ax.set_yscale("log")
            ax2 = ax.twinx()
            with np.errstate(invalid="ignore"):
                z = (rhs / m)
            ax2.plot(X[o], z[o], ":", color="gray")
            ax2.set_ylabel("RHS / measured", fontsize=7, color="gray")
            ax2.set_yscale("log")
        ax.set_xlabel(xl, fontsize=9)
        if logx:
            ax.set_xscale("log"); axes[0, c].set_xscale("linear")
        ax.grid(alpha=0.3); ax.legend(fontsize=6)
    save(fig, out, "ring_bound")

def fig_env(groups_all, out):
    fig, axes = plt.subplots(3, len(SWEEPS), figsize=(4.4 * len(SWEEPS), 9))
    spec = [
        ("NashConv (mean)", [("n1", "measured DeepED", "#0072B2"), ("n1_frozen", "frozen policy (never adapts)", "#000000"),
                             ("n1_unif", "uniform policy", "#666666")], False),
        ("Effective recovery time $\\tau_{eff}$ (env steps)", [("tau_eff", "$\\bar N\\cdot L/$spike", "#D55E00")], False),
        ("Measured / frozen", [("n1_over_frozen", "$\\bar N$ / frozen $\\bar N$", "#009E73")], False),
    ]
    for r, (yl, items, logy) in enumerate(spec):
        for c, name in enumerate(SWEEPS):
            ax = axes[r, c]
            for key, lab, col in items:
                xs, m, lo, hi, _ = summarize(groups_all[name], key)
                if np.all(np.isnan(m)):
                    continue
                X, xl, logx = xaxis(name, xs); o = np.argsort(X)
                ax.plot(X[o], m[o], "--" if col in ("#000000", "#666666") else "-", marker="o", ms=4, color=col, label=lab)
                ax.fill_between(X[o], lo[o], hi[o], color=col, alpha=0.12)
            if r == 0: ax.set_title(SWEEPS[name][1], fontsize=10)
            if c == 0: ax.set_ylabel(yl, fontsize=9)
            if r == 2: ax.set_xlabel(xaxis(name, [1.0])[1], fontsize=9)
            if xaxis(name, [1.0])[2]: ax.set_xscale("log")
            ax.grid(alpha=0.3); ax.legend(fontsize=6)
    save(fig, out, "ring_env_references")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs/ring_plots")
    ap.add_argument("--base_db", default="outputs/RingMain/results.db")
    ap.add_argument("--sweep_root", default="outputs/RingSweep")
    ap.add_argument("--all_seeds", action="store_true")
    ap.add_argument("--sqrt", action="store_true", help="main figure shows NashConv instead of NashConv^2")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    groups_all, bases = {}, {}
    for name in SWEEPS:
        groups_all[name], bases[name] = collect(name, a.base_db, a.sweep_root, a.all_seeds)

    key = "n1" if a.sqrt else "n2"
    rows = fig_main(groups_all, bases, out, key, "time-averaged NashConv" if a.sqrt else "time-averaged NashConv$^2$")
    fig_oracle(groups_all, out)
    fig_env(groups_all, out)
    fig_bound(groups_all, out)

    with open(out / "ring_sweeps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n{'sweep':8s} {'x':>10s} {'n':>3s} {key:>10s}   95% CI")
    for r in rows:
        print(f"{r['sweep']:8s} {r['x']:10g} {r['n_seeds']:3d} {r['mean']:10.4f}   [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]")
    for name, g in groups_all.items():
        mx = max((s.get("diag/clamp_frac", 0.0) for gg in g.values() for s in gg.values()), default=0)
        have = sorted({k for gg in g.values() for s in gg.values() for k in s if k.startswith("diag/")})
        print(f"{name}: max clamp_frac={mx:.3f} | diag metrics found: {len(have)}")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()