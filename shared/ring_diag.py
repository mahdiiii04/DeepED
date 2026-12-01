import numpy as np

from envs.ring import ring_oracle as ro
from envs.gridworld import team_nash as tn


def _centered(x):
    return x - x.mean(-1, keepdims=True)


def _gap_err(q, Q, reduce=np.max):
    """Error of the action GAPS only (what the Smith update uses): constant offsets per state cancel."""
    return float(reduce(np.abs(_centered(q) - _centered(Q))))


def _smith(pi, Q, alpha, safe):
    """Exact simultaneous Smith target from fitness Q. pi, Q: [S, N, M]."""
    S, N, M = pi.shape
    rng = Q.max(-1, keepdims=True) - Q.min(-1, keepdims=True)
    a = np.minimum(alpha, 1.0 / ((M - 1) * rng + 1e-8)) if safe else np.full_like(rng, alpha)
    R = np.clip(Q[..., :, None] - Q[..., None, :], 0, None)           # R[i, j] = [Q_i - Q_j]_+
    t1 = np.einsum("snj,snij->sni", pi, R)
    t2 = pi * R.sum(-2)
    tgt = np.clip(pi + a * (t1 - t2), 0, None)
    return tgt / tgt.sum(-1, keepdims=True)


def ring_diagnostics(algo, env, gamma: float) -> dict:
    """
    Learned quantity vs exact (environment-computed) counterpart, for every parameter of the theory.

    Critic (A3):
      diag/eps_c, eps_c_avg           sup |q - Q|            vs live / average (EMA) policy
      diag/eps_c_gap, eps_c_gap_avg   sup |centered q - centered Q|   (gap error, what the update needs)
      diag/eps_c_gap_mean             mean of the same (typical, not worst case)
    Action range B (A6):
      diag/critic_range               critic's largest action gap          | diag/true_q_range  exact
      diag/step_cond_true             alpha (M-1) B_true (<= 1 means raw Smith step is valid)
    Actor (A4):
      diag/eps_a                      ||target(critic) - pi||_1, how far the actor sits from its own target
      diag/eps_target                 ||target(critic) - target(true Q)||_1, what critic error does to the target
      diag/eps_a_true                 ||target(true Q) - pi||_1, how far the ideal target moves
    Concentrability (A5):
      diag/lambda                     with the critic's target             | diag/lambda_oracle  with true-Q target
    One-step effect on the potential (team value):
      diag/pot_gain_critic_target     V(target(critic)) - V(pi)
      diag/pot_gain_true_target       V(target(true Q)) - V(pi)
      diag/sum_phi2                   sum_i Phi_i^2 (best-response gaps squared; dissipation scale)
    """
    d = algo.state_diagnostics(env.state_observations())
    q = d["q"].double().cpu().numpy()
    pi = d["pi"].double().cpu().numpy()
    pi_avg = d["pi_avg"].double().cpu().numpy()
    tgt = d["target"].double().cpu().numpy()
    ns, R = env.exact_tables()
    lm = algo.loss_module
    alpha, safe = float(lm.alpha), bool(getattr(lm, "safe_step", False))
    M = pi.shape[-1]

    Q0, Q1 = ro.exact_q(ns, R, pi, gamma)
    A0, A1 = ro.exact_q(ns, R, pi_avg, gamma)
    Qt, Qa = np.stack([Q0, Q1], 1), np.stack([A0, A1], 1)

    tgt_true = _smith(pi, Qt, alpha, safe)
    b_true = float(max(ro.q_range(Q0), ro.q_range(Q1)))

    st = tn.team_nash_stats(ns, R, pi, gamma)
    v_old = tn.policy_value(ns, R, pi, gamma).mean()

    return {
        "diag/eps_c": float(np.abs(q - Qt).max()),
        "diag/eps_c_avg": float(np.abs(q - Qa).max()),
        "diag/eps_c_gap": _gap_err(q, Qt),
        "diag/eps_c_gap_avg": _gap_err(q, Qa),
        "diag/eps_c_gap_mean": _gap_err(q, Qt, np.mean),
        "diag/critic_range": float((q.max(-1) - q.min(-1)).max()),
        "diag/true_q_range": b_true,
        "diag/step_cond_true": alpha * (M - 1) * b_true,
        "diag/eps_a": float(np.abs(tgt - pi).sum(-1).max()),
        "diag/eps_target": float(np.abs(tgt - tgt_true).sum(-1).max()),
        "diag/eps_a_true": float(np.abs(tgt_true - pi).sum(-1).max()),
        "diag/lambda": float(ro.concentrability(ns, R, pi, tgt, gamma)),
        "diag/lambda_oracle": float(ro.concentrability(ns, R, pi, tgt_true, gamma)),
        "diag/pot_gain_critic_target": float(tn.policy_value(ns, R, tgt, gamma).mean() - v_old),
        "diag/pot_gain_true_target": float(tn.policy_value(ns, R, tgt_true, gamma).mean() - v_old),
        "diag/sum_phi2": float(st["gap_agent0"] ** 2 + st["gap_agent1"] ** 2),
    }