import torch
import torch.nn.functional as F
from torch import nn

from tensordict.nn import TensorDictModule
from torchrl.modules import ProbabilisticActor
from torchrl.modules.models.multiagent import MultiAgentMLP
from torchrl.data import TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage

from omegaconf import DictConfig


def force_with_threshold(logits, force, threshold):
    """NeuRD logit thresholding: stop pushing a logit further out once it is beyond +-threshold."""
    can_decrease = (logits > -threshold).to(force.dtype)
    can_increase = (logits < threshold).to(force.dtype)
    return can_decrease * force.clamp(max=0.0) + can_increase * force.clamp(min=0.0)


class NeuRD:
    """
    Neural Replicator Dynamics (Hennes et al., AAMAS 2020), Algorithm 1, applied per agent.

      policy evaluation : q(s, a; w) regressed on the Monte-Carlo return R of the taken action
      policy improvement: theta += eta * sum_a grad_theta y(s,a;theta) * (q(s,a) - v(s)),  v = sum_a pi q
                          (all-actions update, gradient taken w.r.t. the logits, not through the softmax),
                          with logit thresholding at +-beta.
    No target policy, no KL loss, no average policy, no target critic.
    """
    name: str = "neurd"

    def __init__(self, env, cfg: DictConfig):
        self.env, self.cfg = env, cfg
        device = cfg.train.device
        self.n_actions = env.full_action_spec_unbatched[env.action_key].shape[-1]
        obs_dim = env.observation_spec["agents", "observation"].shape[-1]

        #───── policy: softmax over logits y(s, a; theta) ─────
        self.policy_net = nn.Sequential(
            MultiAgentMLP(
                n_agent_inputs=obs_dim, n_agent_outputs=self.n_actions, n_agents=env.n_agents,
                centralized=False, share_params=cfg.model.shared_params, device=device,
                depth=cfg.model.depth, num_cells=cfg.model.num_cells, activation_class=nn.Tanh,
            )
        )
        policy_module = TensorDictModule(
            self.policy_net, in_keys=[("agents", "observation")], out_keys=[("agents", "logits")]
        )
        self.policy = ProbabilisticActor(
            policy_module,
            spec=env.full_action_spec_unbatched,
            in_keys=[("agents", "logits")],
            out_keys=[env.action_key],
            distribution_class=torch.distributions.Categorical,
            return_log_prob=False,
        )

        #───── critic: q(s, .; w), one value per action ─────
        self.critic_net = MultiAgentMLP(
            n_agent_inputs=obs_dim, n_agent_outputs=self.n_actions, n_agents=env.n_agents,
            centralized=cfg.model.centralized_critic, share_params=cfg.model.shared_params, device=device,
            depth=cfg.model.depth, num_cells=cfg.model.num_cells, activation_class=nn.Tanh,
        )

        self.gamma = float(cfg.loss.gamma)
        self.threshold = float(cfg.loss.get("neurd_threshold", 2.0))
        self.policy_every = int(cfg.train.get("policy_every", 4))     # paper: 1 policy update per 4 critic updates
        self._steps = 0

        self.replay_buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(cfg.buffer.memory_size, device=device),
            sampler=SamplerWithoutReplacement(),
            batch_size=cfg.train.minibatch_size,
        )
        self.actor_optim = torch.optim.Adam(self.policy_net.parameters(), lr=cfg.train.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic_net.parameters(), lr=cfg.train.critic_lr)

    #───── helpers ─────
    def _action_index(self, a):
        M = self.n_actions
        if a.dim() == 3 and a.shape[-1] == M:
            return a.argmax(-1)                 # one-hot
        if a.dim() == 3:
            return a.squeeze(-1).long()
        return a.long()                         # [B, n_agents] indices

    #───── public interface (same as the other algos) ─────
    def after_collect(self, td):
        """Discounted Monte-Carlo return of every (s, a): Return(s, tau, gamma) in Algorithm 1."""
        r = td.get(("next", "agents", "reward"))                         # [E, T, n_agents, 1]
        d = td.get(("next", "agents", "done")).to(r.dtype)
        assert r.dim() == 4, "expected collector batch shaped [envs, time, agents, 1]"
        G = torch.zeros_like(r)
        run = torch.zeros_like(r[:, 0])
        for t in reversed(range(r.shape[1])):
            run = r[:, t] + self.gamma * (1.0 - d[:, t]) * run
            G[:, t] = run
        td.set("mc_return", G)

    def pre_update(self, td):
        self.replay_buffer.extend(td.reshape(-1))

    def update(self, td):
        cfg = self.cfg
        lc, lp, gn, clip_frac, logit_max, n_pol = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        n_crit = 0
        for _ in range(cfg.train.num_epochs):
            for _ in range(cfg.collector.frames_per_batch // cfg.train.minibatch_size):
                sub = self.replay_buffer.sample()
                obs = sub.get(("agents", "observation"))
                act = self._action_index(sub.get(self.env.action_key))
                G = sub.get("mc_return")

                # --- policy evaluation: regress q(s, a) on the return of the taken action ---
                q_a = self.critic_net(obs).gather(-1, act.unsqueeze(-1))
                loss_c = F.mse_loss(q_a, G)
                self.critic_optim.zero_grad(); loss_c.backward()
                nn.utils.clip_grad_norm_(self.critic_net.parameters(), cfg.train.max_grad_norm)
                self.critic_optim.step()
                lc += loss_c.item(); n_crit += 1
                self._steps += 1

                # --- policy improvement (NeuRD, Eq. 10) ---
                if self._steps % self.policy_every == 0:
                    logits = self.policy_net(obs)                              # y(s, a; theta)
                    c = logits - logits.mean(-1, keepdim=True)                 # centred logits (null direction removed)
                    with torch.no_grad():
                        q = self.critic_net(obs)
                        pi = torch.softmax(logits, dim=-1)
                        adv = q - (pi * q).sum(-1, keepdim=True)               # q(s,a) - v(s), all actions
                        force = force_with_threshold(c, adv, self.threshold)
                    loss_p = -(c * force).sum(-1).mean()                       # grad = sum_a grad y(a) * force(a)
                    self.actor_optim.zero_grad(); loss_p.backward()
                    g = nn.utils.clip_grad_norm_(self.policy_net.parameters(), cfg.train.max_grad_norm)
                    self.actor_optim.step()
                    lp += loss_p.item(); gn += float(g); n_pol += 1
                    clip_frac += float((force != adv).float().mean())
                    logit_max = max(logit_max, float(c.abs().max()))
        return {
            "loss/critic": lc / max(n_crit, 1),
            "loss/objective": lp / max(n_pol, 1),
            "grad/norm": gn / max(n_pol, 1),
            "diag/threshold_frac": clip_frac / max(n_pol, 1),   # share of advantage entries blocked by the threshold
            "diag/logit_abs_max_sup": logit_max,
        }

    def post_update(self, td):
        pass