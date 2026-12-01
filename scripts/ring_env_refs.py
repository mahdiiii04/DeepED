import sys, types
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for name, rel in [("envs", "envs"), ("envs.gridworld", "envs/gridworld"), ("envs.ring", "envs/ring")]:
    if name not in sys.modules:                  # avoid torch-heavy package __init__ files
        m = types.ModuleType(name); m.__path__ = [str(ROOT / rel)]; sys.modules[name] = m
from envs.ring import ring_oracle as ro          # noqa: E402
from envs.gridworld import team_nash as tn       # noqa: E402


def _eq_policy(S, M, theta):
    p = np.zeros((S, 2, M))
    for s in range(S):
        p[s, :, (theta + s) % M] = 1.0
    return p


def env_refs(kw, gamma, ph, start, max_steps=100):
    """Exact environment-side references from the logged phase series ph (one value per iteration)."""
    S, M = int(kw.get("n_states", 4)), int(kw.get("n_actions", 3))
    v, b, sc = float(kw.get("v", 1.0)), float(kw.get("bridge", 0.5)), float(kw.get("payoff_scale", 1.0))
    ph = np.asarray(ph).astype(int)
    tab = {}

    def T(theta):
        if theta not in tab:
            tab[theta] = ro.build_tables(S, M, theta, v, b, sc)
        return tab[theta]

    # exact variation budget over the whole run
    chg = [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]]
    vts = [ro.change_size(T(ph[i - 1])[1], T(ph[i])[1]) for i in chg]
    V_T = float(sum(vts))

    # spike heights: old equilibrium evaluated in the new game
    spikes = [tn.team_nash_stats(*T(ph[i]), _eq_policy(S, M, ph[i - 1]), gamma)["nash_conv"] for i in chg]

    # frozen / uniform references over the measured window
    frozen = _eq_policy(S, M, ph[max(start - 1, 0)])
    unif = np.full((S, 2, M), 1.0 / M)
    nc_f = {th: tn.team_nash_stats(*T(th), frozen, gamma)["nash_conv"] for th in set(ph[start:])}
    nc_u = {th: tn.team_nash_stats(*T(th), unif, gamma)["nash_conv"] for th in set(ph[start:])}
    f = np.array([nc_f[t] for t in ph[start:]]); u = np.array([nc_u[t] for t in ph[start:]])

    # exact action-value range at reference policies (reference for the critic range B)
    def qr(th, pol):
        Q0, Q1 = ro.exact_q(*T(th), pol, gamma)
        return max(ro.q_range(Q0), ro.q_range(Q1))
    th0 = int(ph[start])
    return dict(
        V_T_exact=V_T, vt_mean=float(np.mean(vts)) if vts else 0.0,
        nu_exact=V_T / (len(ph) * max_steps),
        spike_mean=float(np.mean(spikes)) if spikes else np.nan,
        n1_frozen=float(f.mean()), n2_frozen=float((f ** 2).mean()),
        n1_unif=float(u.mean()), n2_unif=float((u ** 2).mean()),
        B_eq=qr(th0, _eq_policy(S, M, th0)), B_unif=qr(th0, unif),
    )