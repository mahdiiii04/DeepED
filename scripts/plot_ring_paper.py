"""
Paper figures for the ring game (DeepED, raw Smith step = deep_ed_safe).

    python scripts/plot_ring_paper.py --out_dir outputs/ring_paper [--metric n2|n1] [--bound] [--no_frozen]

Figures (pdf + png)
  fig_ring_knobs       floor vs each knob (change rate, actor lr, actor epochs, critic lr, step size, exploration),
                       with the exact "never adapts" reference
  fig_ring_mechanism   what happens after a payoff switch: NashConv, critic gap error, target error, actor lag
  fig_ring_proxies     per-run floor vs measured eps_a and eps_c(gap), with a linear fit
  fig_ring_bound       (only with --bound) Theorem-1 right-hand side from measured inputs vs measured floor
  ring_knobs.csv, ring_summary.csv

Conventions
  * window = everything after the first phase change; floor = mean over the window of NashConv^2 (or NashConv)
  * the first phase is excluded from the bound too: T = window length in iterations, V_T = variation inside the window
  * eps_c in the bound is the centred (gap) critic error; "mean" inputs are window averages, "sup" inputs are window maxima
  * the frozen reference is evaluated on the same window as the measured floor
  * CIs are 95% bootstrap over seeds
"""
import argparse, csv, glob, sqlite3, sys
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from ring_env_refs import env_refs          # exact environment references (frozen policy)
except Exception:
    env_refs = None

ALGO, N_AG = "deep_ed_safe", 2
PAL = ["#000000", "#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#999999"]
C_MAIN, C_BASE = "#0072B2", "#D55E00"
YLAB = {"n2": "time-averaged NashConv$^2$", "n1": "time-averaged NashConv"}
DIAG = ["diag/eps_a", "diag/eps_c", "diag/eps_c_avg", "diag/eps_c_gap", "diag/eps_c_gap_avg",
        "diag/eps_c_gap_mean", "diag/eps_target", "diag/critic_range", "diag/true_q_range",
        "diag/lambda", "diag/clamp_frac"]
TERMS = [("init", "initialization", "#999999"), ("change", "exogenous change", "#D55E00"),
         ("actor", "actor", "#0072B2"), ("critic", "critic (gap)", "#009E73"),
         ("simult", "simultaneity", "#CC79A7")]
ROWS_OUT = []

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "legend.fontsize": 7, "legend.frameon": False})


# ------------------------------------------------------------------ data
def dig(cfg, dotted, default=None):
    for k in dotted.split("."):
        if not isinstance(cfg, dict) or k not in cfg:
            return default
        cfg = cfg[k]
    return cfg


def series(conn, rid, metric):
    rows = conn.execute("SELECT global_step, value FROM metrics WHERE run_id=? AND metric=? ORDER BY id",
                        (rid, metric)).fetchall()
    if not rows:
        return np.array([]), np.array([])
    s, v = zip(*rows)
    return np.array(s, float), np.array(v, float)


def bound(st, mode):
    """Theorem-1 RHS (centred critic error) from window-mean or window-sup inputs."""
    sfx = "" if mode == "mean" else ":max"
    eps_a, eps_c = st.get("diag/eps_a" + sfx), st.get("diag/eps_c_gap" + sfx)
    B, lam = st.get("diag/critic_range" + sfx), st.get("diag/lambda" + sfx)
    if any(x is None for x in (eps_a, eps_c, B, lam)):
        return {}
    N, g, M, Rmax, T = N_AG, st["gamma"], st["M"], st["Rmax"], st["T"]
    CR = max(1.0, Rmax)
    a_lo, a_hi = st.get("diag/alpha_min", st["alpha"]), st.get("diag/alpha_max", st["alpha"])
    kappa = Rmax * (1 + g) / (1 - g) ** 3
    raw = dict(init=4 * N * Rmax / ((1 - g) * T),
               change=2 * N * CR * st["V_win"] / ((1 - g) ** 2 * T),
               actor=N * Rmax * eps_a / (1 - g) ** 2,
               critic=4 * a_hi * N * M * Rmax * eps_c / (1 - g) ** 2,
               simult=2 * kappa * N * (N - 1) * (M - 1) ** 2 * B ** 2 * a_hi ** 2)
    pref = lam * N / (a_lo * (1 - g))
    out = {f"{mode}:{k}": pref * v for k, v in raw.items()}
    out[f"{mode}:RHS"] = sum(out.values())
    return out


def run_stats(conn, rid, cfg):
    steps, nc = series(conn, rid, "nash/nash_conv")
    _, ph = series(conn, rid, "env/phase")
    if len(nc) == 0:
        return None
    if np.any(np.diff(steps) <= 0):
        print(f"  [skip] run {rid}: repeated/unsorted steps (DB appended twice?)")
        return None
    n = len(nc)
    chg = [i for i in range(1, min(n, len(ph))) if ph[i] != ph[i - 1]]
    start = chg[0] if chg else int(0.2 * n)
    w = slice(start, n)
    kw = dig(cfg, "env.kwargs", {}) or {}
    v, sc = float(kw.get("v", 1.0)), float(kw.get("payoff_scale", 1.0))
    st = dict(n1=float(np.mean(nc[w])), n2=float(np.mean(nc[w] ** 2)), T=n - start, n_phases=len(chg),
              gamma=float(dig(cfg, "loss.gamma")), alpha=float(dig(cfg, "loss.alpha")),
              M=int(kw.get("n_actions", 3)), Rmax=sc * v)
    for k in DIAG:
        _, x = series(conn, rid, k)
        if len(x) > start:
            st[k], st[k + ":max"] = float(np.mean(x[w])), float(np.max(x[w]))
    for k, f in (("diag/alpha_min", np.min), ("diag/alpha_max", np.max)):
        _, x = series(conn, rid, k)
        if len(x) > start:
            st[k] = float(f(x[w]))
    _, vt = series(conn, rid, "env/V_T")
    st["V_win"] = float(vt[-1] - vt[start]) if len(vt) > start else 0.0
    st["alpha_fallback"] = "diag/alpha_min" not in st
    if env_refs is not None:
        try:
            st.update(env_refs(kw, st["gamma"], ph[:n], start, dig(cfg, "env.max_steps", 100)))
        except Exception as e:
            print(f"  [note] env_refs failed for run {rid}: {e}")
    for mode in ("mean", "sup"):
        st.update(bound(st, mode))
    return st


_RUNS = {}
def runs_of(db):
    """[{seed, cfg, st}] for deep_ed_safe runs of one DB (cached)."""
    if db not in _RUNS:
        out = []
        if Path(db).exists():
            conn = sqlite3.connect(db)
            for rid, seed, cj in conn.execute("SELECT run_id, seed, cfg_json FROM runs WHERE algo_name=?",
                                              (ALGO,)).fetchall():
                cfg = yaml.safe_load(cj)
                st = run_stats(conn, rid, cfg)
                if st:
                    out.append(dict(seed=int(seed), cfg=cfg, st=st))
            conn.close()
        else:
            print(f"  [missing] {db}")
        _RUNS[db] = out
    return _RUNS[db]


def group_by_param(db, param):
    g = {}
    for r in runs_of(db):
        x = dig(r["cfg"], param)
        if x is not None:
            g.setdefault(float(x), {})[r["seed"]] = r["st"]
    return g


def make_groups(base, others, param, all_seeds):
    if not Path(base).exists():
        return None, None
    bg = group_by_param(base, param)
    if not bg:
        return None, None
    bx = next(iter(bg))
    groups = dict(bg)
    for db in sorted(glob.glob(others)):
        for x, s in group_by_param(db, param).items():
            if x in groups:
                print(f"  [warn] {param}={x} found in several DBs, merging seeds")
                groups[x].update(s)
            else:
                groups[x] = s
    if not all_seeds and len(groups) > 1:
        common = set.intersection(*[set(s) for s in groups.values()])
        groups = {x: {k: v for k, v in s.items() if k in common} for x, s in groups.items()}
    return groups, bx


def boot_ci(x, n=4000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), float(x[0]), float(x[0])
    m = np.random.default_rng(0).choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def vals(group, key):
    return [s[key] for s in group.values() if key in s and np.isfinite(s[key])]


def band(a, n=2000):
    a = np.asarray(a); S = a.shape[0]
    idx = np.random.default_rng(0).integers(0, S, (n, S))
    bm = a[idx].mean(1)
    return a.mean(0), np.percentile(bm, 2.5, 0), np.percentile(bm, 97.5, 0)


def save(fig, out, stem):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=220)
    plt.close(fig)


# ------------------------------------------------------------------ fig 1: knobs
def knob_panels(root):
    R = lambda n: f"{root}/{n}/results.db"
    return [
        dict(id="phase", title="(a) change rate $\\nu \\propto 1/L$", param="env.kwargs.phase_length",
             xlabel="$1/L$  ($\\times10^{-3}$ phase changes per env step)", inv=True, fit=True,
             base=R("RingMain"), others=f"{root}/RingSweep_phase_*/results.db"),
        dict(id="actorlr", title="(b) actor accuracy: learning rate", param="train.actor_lr",
             xlabel="actor learning rate", logx=True,
             base=R("RingMain"), others=f"{root}/RingSweep_actorlr_*/results.db"),
        dict(id="epochs", title="(c) actor accuracy: epochs / iteration (contrast)", param="train.num_epochs",
             xlabel="actor epochs per iteration", ticks=True,
             base=R("RingMain2"), others=f"{root}/RingEpochs_*/results.db"),
        dict(id="criticlr", title="(d) critic quality: critic learning rate", param="train.critic_lr",
             xlabel="critic learning rate", logx=True,
             base=R("RingMain2"), others=f"{root}/RingCrit*/results.db"),
        dict(id="alpha", title="(e) evolutionary step $\\alpha$", param="loss.alpha",
             xlabel="$\\alpha$", logx=True,
             base=R("RingMain"), others=f"{root}/RingSweep_alpha_*/results.db"),
    ]


def draw_sweep(ax, groups, bx, p, key, frozen):
    xs = sorted(groups)
    if p.get("inv"):
        X = np.array([1.0 / x for x in xs]) * 1e3          # axis shown in units of 1e-3
    else:
        X = np.array(xs, float)
    o = np.argsort(X)
    st = [boot_ci(vals(groups[x], key)) for x in xs]
    m, lo, hi = (np.array([s[i] for s in st]) for i in range(3))
    ax.fill_between(X[o], lo[o], hi[o], color=C_MAIN, alpha=0.2, lw=0)
    ax.plot(X[o], m[o], "-o", color=C_MAIN, lw=1.6, ms=4)
    ax.plot(X[xs.index(bx)], m[xs.index(bx)], "*", ms=13, color=C_BASE, zorder=5, label="default setting")
    if frozen:
        fm = np.array([boot_ci(vals(groups[x], f"{key}_frozen"))[0] for x in xs])
        if np.all(np.isfinite(fm)):
            ax.plot(X[o], fm[o], "--", color="k", lw=1, label="never adapts (frozen)")
    if p.get("fit") and len(xs) >= 3:
        c = np.polyfit(X, m, 1)
        r2 = 1 - np.sum((m - np.polyval(c, X)) ** 2) / np.sum((m - m.mean()) ** 2)
        xx = np.linspace(X.min(), X.max(), 50)
        ax.plot(xx, np.polyval(c, xx), ":", color="gray", label=f"linear in $1/L$, $R^2$={r2:.2f}")
    if p.get("logx"):
        ax.set_xscale("log")
    if p.get("ticks"):
        ax.set_xticks(X); ax.set_xticklabels([f"{x:g}" for x in X])
    for x, mm, l, h in zip(xs, m, lo, hi):
        ROWS_OUT.append(dict(panel=p["id"], x=x, n_seeds=len(vals(groups[x], key)), mean=mm, ci_lo=l, ci_hi=h, metric=key))
    ax.set_xlabel(p["xlabel"]); ax.set_title(p["title"]); ax.legend()


def draw_bars(ax, items, key, title):
    items = [(lab, [d for d in dbs if runs_of(d)]) for lab, dbs in items]
    items = [(lab, dbs) for lab, dbs in items if dbs]
    for i, (lab, dbs) in enumerate(items):
        v = [r["st"][key] for d in dbs for r in runs_of(d) if key in r["st"]]
        m, lo, hi = boot_ci(v)
        ax.bar(i, m, width=0.6, color=PAL[i % len(PAL)], alpha=0.35)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color="k", capsize=3, lw=1)
        ax.plot(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, ".", ms=3, color="k", alpha=0.5)
        ROWS_OUT.append(dict(panel="explore", x=lab, n_seeds=len(v), mean=m, ci_lo=lo, ci_hi=hi, metric=key))
    ax.set_xticks(range(len(items))); ax.set_xticklabels([l for l, _ in items], fontsize=7)
    ax.set_title(title)


def fig_knobs(a, out):
    R = lambda n: f"{a.root}/{n}/results.db"
    P = knob_panels(a.root)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    axes = axes.ravel()
    for ax, p in zip(axes, P):
        groups, bx = make_groups(p["base"], p["others"], p["param"], a.all_seeds)
        if groups is None:
            ax.text(0.5, 0.5, "missing data", ha="center", va="center", transform=ax.transAxes, color="gray")
            ax.set_title(p["title"]); continue
        draw_sweep(ax, groups, bx, p, a.metric, not a.no_frozen)
    draw_bars(axes[5], [("default", [R("RingMain2")]),
                        ("critic noise\n$\\sigma$=0.2", sorted(glob.glob(f"{a.root}/RingNoise_*/results.db"))),
                        ("entropy bonus\nremoved", sorted(glob.glob(f"{a.root}/RingEntropy_*/results.db")))],
              a.metric, "(f) exploration (outside the theorem)")
    for i in (0, 3):
        axes[i].set_ylabel(YLAB[a.metric])
    save(fig, out, "fig_ring_knobs")


# ------------------------------------------------------------------ fig 2: mechanism
def post_switch(db, mets, Kmax):
    conn = sqlite3.connect(db)
    acc = {m: [] for m in mets}
    for rid, cj in conn.execute("SELECT run_id, cfg_json FROM runs WHERE algo_name=?", (ALGO,)).fetchall():
        cfg = yaml.safe_load(cj)
        kw = dig(cfg, "env.kwargs", {}) or {}
        K = min(Kmax, int(float(kw.get("phase_length", 2000)) // float(dig(cfg, "env.max_steps", 100))))
        _, ph = series(conn, rid, "env/phase")
        chg = [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]][1:]       # skip the first phase
        for m in mets:
            _, x = series(conn, rid, m)
            seg = [x[i:i + K] for i in chg if len(x) and i + K <= len(x)]
            if seg:
                acc[m].append(np.mean(seg, 0))
    conn.close()
    return {m: (np.stack(v) if v else None) for m, v in acc.items()}


def fig_mechanism(db, a, out):
    mets = ["nash/nash_conv", "diag/eps_c", "diag/eps_c_gap", "diag/eps_target", "diag/eps_a", "diag/critic_range"]
    if not Path(db).exists():
        print(f"  [missing] {db}"); return
    D = post_switch(db, mets, a.K)
    if D["nash/nash_conv"] is None:
        return
    t = np.arange(D["nash/nash_conv"].shape[1])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    m, lo, hi = band(D["nash/nash_conv"])
    ax[0].fill_between(t, lo, hi, color=C_MAIN, alpha=0.2, lw=0); ax[0].plot(t, m, "-o", ms=3, color=C_MAIN)
    ax[0].set_yscale("log"); ax[0].set_ylabel("NashConv"); ax[0].set_title("(a) NashConv after a payoff switch")
    chain = [("diag/eps_c_gap", "critic gap error", PAL[5]), ("diag/eps_target", "target error", PAL[3]),
             ("diag/eps_a", "actor-target distance $\\epsilon_a$", PAL[1])]
    for key, lab, col in chain:
        if D[key] is None:
            continue
        m, lo, hi = band(D[key]); s = m.max()
        ax[1].fill_between(t, lo / s, hi / s, color=col, alpha=0.15, lw=0)
        ax[1].plot(t, m / s, "-o", ms=3, color=col, label=lab)
        ax[1].plot(t[m.argmax()], 1.0, "v", color=col, ms=7)
    m, _, _ = band(D["nash/nash_conv"]); ax[1].plot(t, m / m.max(), "k--", lw=1, label="NashConv")
    ax[1].set_ylabel("normalised by own peak"); ax[1].set_title("(b) error chain (triangles = peaks)"); ax[1].legend()
    for key, lab, col, ls in [("diag/eps_c", "raw critic error (sup over $s,a$)", PAL[4], "-"),
                              ("diag/eps_c_gap", "gap-only critic error", PAL[5], "-"),
                              ("diag/critic_range", "critic action range $B$", PAL[7], "--")]:
        if D[key] is None:
            continue
        m, lo, hi = band(D[key])
        ax[2].fill_between(t, lo, hi, color=col, alpha=0.15, lw=0); ax[2].plot(t, m, ls, marker="o", ms=3, color=col, label=lab)
    ax[2].set_yscale("log"); ax[2].set_title("(c) raw error is an offset, gap error a transient"); ax[2].legend()
    for x in ax:
        x.set_xlabel("iterations after a switch (1 iter = 100 env steps)")
    save(fig, out, "fig_ring_mechanism")


# ------------------------------------------------------------------ experiments with gap diagnostics
def new_experiments(root):
    dbs = [f"{root}/RingMain2/results.db"]
    for pat in ("RingCrit*", "RingEpochs_*", "RingNoise_*", "RingEntropy_*"):
        dbs += sorted(glob.glob(f"{root}/{pat}/results.db"))
    dbs = [d for d in dbs if Path(d).exists() and runs_of(d)]
    lab = lambda d: "base" if Path(d).parent.name == "RingMain2" else Path(d).parent.name.replace("Ring", "", 1).replace("_", " ")
    return [(lab(d), d) for d in dbs]


def ols(X, y, nb=2000):
    A = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = A @ beta
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    bs = [np.linalg.lstsq(A[i], y[i], rcond=None)[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(nb))]
    return beta, np.percentile(bs, [2.5, 97.5], 0), r2, pred


def fig_proxies(exps, out):
    pts = []
    for i, (_, db) in enumerate(exps):
        for r in runs_of(db):
            s = r["st"]
            if all(k in s for k in ("n2", "diag/eps_a", "diag/eps_c_gap")):
                pts.append((i, s["n2"], s["diag/eps_a"], s["diag/eps_c_gap"]))
    if len(pts) < 8:
        print("  [skip] fig_ring_proxies: not enough runs with gap diagnostics"); return
    idx, y, ea, ec = np.array(pts).T
    idx = idx.astype(int)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for k, (xv, xl) in enumerate([(ec, "critic gap error $\\epsilon_c$ (window mean)"), (ea, "actor-target distance $\\epsilon_a$ (window mean)")]):
        for i, (lab, _) in enumerate(exps):
            s = idx == i
            if s.any():
                ax[k].plot(xv[s], y[s], ".", ms=4, color=PAL[i % len(PAL)], alpha=0.5)
                ax[k].plot(xv[s].mean(), y[s].mean(), "o", ms=8, mec="k", color=PAL[i % len(PAL)], label=lab if k == 0 else None)
        ax[k].set_xlabel(xl); ax[k].set_ylabel("floor  (NashConv$^2$)")
    ax[0].set_title("(a) floor vs critic error"); ax[1].set_title("(b) floor vs actor lag"); ax[0].legend()
    beta, ci, r2, pred = ols(np.column_stack([ea, ec]), y)
    for i, (lab, _) in enumerate(exps):
        s = idx == i
        ax[2].plot(pred[s], y[s], ".", ms=4, color=PAL[i % len(PAL)], alpha=0.6)
    lim = [min(y.min(), pred.min()), max(y.max(), pred.max())]
    ax[2].plot(lim, lim, "k--", lw=1)
    ax[2].set_xlabel("predicted: $b_0 + b_a\\epsilon_a + b_c\\epsilon_c$"); ax[2].set_ylabel("measured floor")
    ax[2].set_title(f"(c) linear fit, $R^2$={r2:.2f}")
    ax[2].text(0.04, 0.96, f"$b_a$={beta[1]:.1f} [{ci[0,1]:.1f}, {ci[1,1]:.1f}]\n$b_c$={beta[2]:.1f} [{ci[0,2]:.1f}, {ci[1,2]:.1f}]",
               transform=ax[2].transAxes, va="top", fontsize=7)
    print(f"\nproxy regression on {len(y)} runs: R2={r2:.3f}  b_a={beta[1]:.2f} [{ci[0,1]:.2f},{ci[1,1]:.2f}]  "
          f"b_c={beta[2]:.2f} [{ci[0,2]:.2f},{ci[1,2]:.2f}]  corr(eps_a,eps_c)={np.corrcoef(ea, ec)[0,1]:.2f}")
    save(fig, out, "fig_ring_proxies")


# ------------------------------------------------------------------ optional appendix: bound
def fig_bound(exps, out):
    ex = [(l, d) for l, d in exps if any("sup:RHS" in r["st"] for r in runs_of(d))]
    if not ex:
        print("  [skip] fig_ring_bound: no runs with all bound inputs"); return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    labs = [l for l, _ in ex]
    shares = np.zeros((len(ex), len(TERMS)))
    meas, rm, rs, held = [], [], [], []
    for i, (_, db) in enumerate(ex):
        S = [r["st"] for r in runs_of(db) if "sup:RHS" in r["st"]]
        shares[i] = np.mean([[s[f"sup:{k}"] / s["sup:RHS"] for k, _, _ in TERMS] for s in S], 0)
        meas.append(np.mean([s["n2"] for s in S])); rm.append(np.mean([s["mean:RHS"] for s in S]))
        rs.append(np.mean([s["sup:RHS"] for s in S])); held.append(np.mean([s["sup:RHS"] >= s["n2"] for s in S]))
        if any(s["alpha_fallback"] for s in S):
            print(f"  [note] {labs[i]}: alpha_min/max not logged, config alpha used in the bound")
    b = np.zeros(len(ex))
    for j, (_, lab, col) in enumerate(TERMS):
        ax[0].bar(range(len(ex)), shares[:, j], bottom=b, color=col, label=lab); b += shares[:, j]
    ax[0].set_xticks(range(len(ex))); ax[0].set_xticklabels(labs, rotation=35, ha="right", fontsize=7)
    ax[0].set_ylabel("share of bound (sup inputs)"); ax[0].set_title("(a) which term dominates"); ax[0].legend(ncol=2)
    w = 0.27; xi = np.arange(len(ex))
    ax[1].bar(xi - w, meas, w, color=C_MAIN, label="measured floor")
    ax[1].bar(xi, rm, w, color="#E69F00", label="bound, window-mean inputs")
    ax[1].bar(xi + w, rs, w, color=C_BASE, label="bound, window-sup inputs")
    for x, m_, r_ in zip(xi, meas, rs):
        ax[1].text(x + w, r_ * 1.15, f"{r_ / m_:.0f}$\\times$", ha="center", fontsize=6)
    ax[1].set_yscale("log"); ax[1].set_xticks(xi); ax[1].set_xticklabels(labs, rotation=35, ha="right", fontsize=7)
    ax[1].set_ylabel("NashConv$^2$"); ax[1].set_title("(b) bound vs measured (numbers: sup-bound / measured)"); ax[1].legend()
    print("\nbound holds with sup inputs (fraction of runs):", {l: round(h, 2) for l, h in zip(labs, held)})
    save(fig, out, "fig_ring_bound")


# ------------------------------------------------------------------ tables
def write_summary(exps, out):
    keys = ["n1", "n2", "diag/eps_a", "diag/eps_c", "diag/eps_c_gap", "diag/eps_target", "diag/critic_range",
            "diag/lambda", "mean:RHS", "sup:RHS"]
    rows = []
    for lab, db in exps:
        R = runs_of(db)
        row = dict(experiment=lab, n_runs=len(R))
        for k in keys:
            m, lo, hi = boot_ci([r["st"][k] for r in R if k in r["st"]])
            row[k], row[k + "_lo"], row[k + "_hi"] = m, lo, hi
        rows.append(row)
    if rows:
        with open(out / "ring_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\n{'experiment':24s} {'n':>3s} {'NashConv2':>10s} {'eps_a':>8s} {'eps_c':>8s} {'eps_c_gap':>9s} {'eps_tgt':>8s}")
        for r in rows:
            f_ = lambda k: f"{r[k]:.4f}" if np.isfinite(r[k]) else "   n/a"
            print(f"{r['experiment']:24s} {r['n_runs']:3d} {f_('n2'):>10s} {f_('diag/eps_a'):>8s} "
                  f"{f_('diag/eps_c'):>8s} {f_('diag/eps_c_gap'):>9s} {f_('diag/eps_target'):>8s}")
    if ROWS_OUT:
        with open(out / "ring_knobs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS_OUT[0])); w.writeheader(); w.writerows(ROWS_OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--out_dir", default="outputs/ring_paper")
    ap.add_argument("--metric", default="n2", choices=["n1", "n2"])
    ap.add_argument("--all_seeds", action="store_true", help="do not restrict to seeds common to all settings")
    ap.add_argument("--no_frozen", action="store_true", help="hide the never-adapts reference")
    ap.add_argument("--bound", action="store_true", help="also draw the (loose) Theorem-1 bound figure")
    ap.add_argument("--K", type=int, default=20, help="iterations shown after a switch")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    fig_knobs(a, out)
    fig_mechanism(f"{a.root}/RingMain2/results.db", a, out)
    exps = new_experiments(a.root)
    fig_proxies(exps, out)
    if a.bound:
        fig_bound(exps, out)
    write_summary(exps, out)
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()