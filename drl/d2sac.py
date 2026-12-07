# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""D2SAC (Du H. et al., Diffusion-Based Reinforcement Learning for Edge-Enabled AI-Generated Content Services, IEEE TMC
23(9), 2024, arXiv 2303.13052), rewritten in plain PyTorch for the step-batching environment of this repository.

Structure and hyperparameters follow the paper (Tables I and II, Algorithm 1) and the authors' AGOD code (mirror
HongyangDu/AGOD, commit 00cf5e88, read only; main.py, policy/diffusion_sac.py, diffusion/{diffusion,model,helpers}.py):
  actor   denoising network eps_theta(x_t, t, s): sinusoidal time embedding (16) -> FC Mish (32) -> FC (16), concatenated
          with x_t and s -> FC Mish (256) -> FC Mish (256) -> FC Tanh (|A|); epsilon prediction, VP beta schedule
          (beta_min 0.1, beta_max 10), T = 5 denoising steps, no clipping of the denoised x0; x_T ~ N(0, I), reverse
          chain with posterior noise except at t = 0; pi(s) = softmax(x_0) (masked here, see drl_env.py).
  critics two Q networks FC Mish (256) -> FC Mish (256) -> FC (|A|), Q_min = min(Q1, Q2) in the actor loss and in the
          target.
  losses  actor  -(alpha H(pi(s)) + pi(s)^T Q_min(s)), gradient through the whole reverse chain;
          critic MSE(Q1(s, a), y) + MSE(Q2(s, a), y), y = 3-step return + gamma^k (1 - done) pi_target(s')^T Q_min_target(s')
          (no entropy term in the target, as in the code).
  update  per gradient step: critic first, then actor (with the updated critic), then soft update of the target actor
          and the target critics (tau = 0.005).
  hyper   actor lr 1e-4, critic lr 1e-3, Adam with weight decay 1e-4, batch 512, buffer 1e6, gamma 0.95, n-step 3,
          alpha 0.05 (fixed), 1000 transitions per collect followed by 1000 gradient steps (tianshou offpolicy_trainer
          with step_per_collect = 1000 and update_per_step = 1), actions sampled from pi during training, argmax at test.
Speed only (same mathematics): the time embedding of the 5 denoising steps is computed once per chain (the time MLP of
identical rows); on the GPU the whole gradient step and the batch-1 action sampling are captured as CUDA graphs
(replays draw fresh noise); check_graph.py compares graph and eager updates with the noise switched off.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9  # masked logits (exp underflows to exactly 0; finite, so p * log p and its gradient stay finite)

HP = {"actor_lr": 1e-4, "critic_lr": 1e-3, "wd": 1e-4, "batch": 512, "buffer": 1_000_000, "gamma": 0.95, "n_step": 3,
      "tau": 0.005, "alpha": 0.05, "T": 5, "hidden": 256, "t_dim": 16, "beta_min": 0.1, "beta_max": 10.0,
      "step_per_collect": 1000, "update_per_step": 1.0}


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        e = math.log(10000.0) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -e)
        x = t.float()[:, None] * freqs[None, :]
        return torch.cat((x.sin(), x.cos()), dim=-1)


def vp_betas(T, bmin, bmax):
    t = np.arange(1, T + 1, dtype=np.float64)
    alpha = np.exp(-bmin / T - 0.5 * (bmax - bmin) * (2 * t - 1) / T ** 2)
    return 1.0 - alpha


class NoiseNet(nn.Module):
    def __init__(self, sdim, adim, hidden=256, t_dim=16):
        super().__init__()
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(t_dim), nn.Linear(t_dim, 2 * t_dim), nn.Mish(),
                                      nn.Linear(2 * t_dim, t_dim))
        self.mid = nn.Sequential(nn.Linear(sdim + adim + t_dim, hidden), nn.Mish(), nn.Linear(hidden, hidden), nn.Mish(),
                                 nn.Linear(hidden, adim))

    def forward(self, x, temb, s):
        """temb: time embedding of this step, shape (t_dim,) (same for every row)"""
        return torch.tanh(self.mid(torch.cat([x, temb.expand(x.shape[0], -1), s], dim=1)))


class DiffusionActor(nn.Module):
    def __init__(self, sdim, adim, hidden=256, t_dim=16, T=5, bmin=0.1, bmax=10.0):
        super().__init__()
        self.adim, self.T = adim, int(T)
        self.det = False  # True only in check_graph.py: no noise, deterministic chain
        self.net = NoiseNet(sdim, adim, hidden, t_dim)
        b = vp_betas(self.T, bmin, bmax)
        a = 1.0 - b
        ac = np.cumprod(a)
        acp = np.concatenate([[1.0], ac[:-1]])
        pv = b * (1.0 - acp) / (1.0 - ac)
        f = lambda v: torch.tensor(np.asarray(v, np.float64), dtype=torch.float32)  # noqa: E731
        self.register_buffer("sr_ac", f(np.sqrt(1.0 / ac)))
        self.register_buffer("srm1_ac", f(np.sqrt(1.0 / ac - 1.0)))
        self.register_buffer("c1", f(b * np.sqrt(acp) / (1.0 - ac)))
        self.register_buffer("c2", f((1.0 - acp) * np.sqrt(a) / (1.0 - ac)))
        self.register_buffer("sd", f(np.exp(0.5 * np.log(np.maximum(pv, 1e-20)))))
        self.register_buffer("tsteps", torch.arange(self.T, dtype=torch.long))

    def x0(self, s):
        B = s.shape[0]
        temb = self.net.time_mlp(self.tsteps)  # (T, t_dim)
        x = torch.zeros(B, self.adim, device=s.device) if self.det else torch.randn(B, self.adim, device=s.device)
        for i in reversed(range(self.T)):
            eps = self.net(x, temb[i], s)
            xr = self.sr_ac[i] * x - self.srm1_ac[i] * eps
            mean = self.c1[i] * xr + self.c2[i] * x
            if i > 0 and not self.det:
                x = mean + self.sd[i] * torch.randn_like(x)
            else:
                x = mean
        return x

    def forward(self, s, mask):
        """action probabilities pi(s) = softmax(x_0) over the valid actions"""
        return F.softmax(self.x0(s).masked_fill(~mask, NEG), dim=-1)


class DoubleCritic(nn.Module):
    def __init__(self, sdim, adim, hidden=256):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(sdim, hidden), nn.Mish(), nn.Linear(hidden, hidden), nn.Mish(),  # noqa
                                   nn.Linear(hidden, adim))
        self.q1, self.q2 = mk(), mk()

    def forward(self, s):
        return self.q1(s), self.q2(s)

    def q_min(self, s):
        return torch.min(*self.forward(s))


def entropy(p):
    return -(p * torch.log(p.clamp_min(1e-30))).sum(-1)


class Replay:
    """single-stream replay buffer (one environment), n-step returns at sampling time (as tianshou)"""

    def __init__(self, cap, odim, adim):
        self.cap, self.size = int(cap), 0
        self.o = np.zeros((self.cap, odim), np.float32)
        self.o2 = np.zeros((self.cap, odim), np.float32)
        self.m = np.zeros((self.cap, adim), bool)
        self.m2 = np.zeros((self.cap, adim), bool)
        self.a = np.zeros(self.cap, np.int64)
        self.r = np.zeros(self.cap, np.float32)
        self.d = np.zeros(self.cap, bool)

    def full(self):
        return self.size >= self.cap

    def add(self, o, m, a, r, o2, m2, d):
        i = self.size
        self.o[i], self.m[i], self.a[i], self.r[i], self.o2[i], self.m2[i], self.d[i] = o, m, a, r, o2, m2, d
        self.size += 1

    def sample(self, B, n, gamma, rng):
        idx = rng.integers(0, self.size, B)
        R = np.zeros(B, np.float32)
        disc = np.ones(B, np.float32)
        end = idx.copy()
        alive = np.ones(B, bool)
        for k in range(n):
            j = idx + k
            ok = alive & (j < self.size)
            jj = np.where(ok, j, idx)
            R += np.where(ok, disc * self.r[jj], 0.0).astype(np.float32)
            end = np.where(ok, jj, end)
            disc = np.where(ok, disc * gamma, disc).astype(np.float32)
            alive = ok & ~self.d[jj]
        return {"o": self.o[idx], "m": self.m[idx], "a": self.a[idx], "R": R, "disc": disc,
                "o2": self.o2[end], "m2": self.m2[end], "d": self.d[end].astype(np.float32)}


KEYS = ("o", "m", "a", "R", "disc", "o2", "m2", "d")


class D2SAC:
    def __init__(self, odim, adim, device="cpu", hp=None, seed=0, graph=True):
        self.hp = dict(HP, **(hp or {}))
        h = self.hp
        torch.manual_seed(seed)
        self.dev = torch.device(device)
        self.graph_on = bool(graph) and self.dev.type == "cuda"
        mkA = lambda: DiffusionActor(odim, adim, h["hidden"], h["t_dim"], h["T"], h["beta_min"], h["beta_max"])  # noqa
        self.actor, self.critic = mkA().to(self.dev), DoubleCritic(odim, adim, h["hidden"]).to(self.dev)
        self.actor_t, self.critic_t = mkA().to(self.dev), DoubleCritic(odim, adim, h["hidden"]).to(self.dev)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        for p in list(self.actor_t.parameters()) + list(self.critic_t.parameters()):
            p.requires_grad_(False)
        cap = self.dev.type == "cuda"
        self.aopt = torch.optim.Adam(self.actor.parameters(), lr=h["actor_lr"], weight_decay=h["wd"], capturable=cap)
        self.copt = torch.optim.Adam(self.critic.parameters(), lr=h["critic_lr"], weight_decay=h["wd"], capturable=cap)
        self.odim, self.adim = odim, adim
        self.updates = 0
        self.S = None
        self.g_upd = None
        self.g_act = None

    # ------------------------------------------------------------------ gradient step
    def _alloc(self, b):
        self.S = {k: torch.from_numpy(np.ascontiguousarray(b[k])).to(self.dev).clone() for k in KEYS}

    def _load(self, b):
        for k in KEYS:
            self.S[k].copy_(torch.from_numpy(np.ascontiguousarray(b[k])), non_blocking=False)

    def _soft(self, net, tgt):
        tp = [p.data for p in tgt.parameters()]
        sp = [p.data for p in net.parameters()]
        torch._foreach_mul_(tp, 1.0 - self.hp["tau"])
        torch._foreach_add_(tp, sp, alpha=self.hp["tau"])

    def _core(self):
        S, h = self.S, self.hp
        with torch.no_grad():
            p2 = self.actor_t(S["o2"], S["m2"])
            v2 = (p2 * self.critic_t.q_min(S["o2"])).sum(-1)
            y = (S["R"] + S["disc"] * (1.0 - S["d"]) * v2)[:, None]
        q1, q2 = self.critic(S["o"])
        a = S["a"][:, None]
        closs = F.mse_loss(q1.gather(1, a), y) + F.mse_loss(q2.gather(1, a), y)
        self.copt.zero_grad(set_to_none=True)
        closs.backward()
        self.copt.step()
        p = self.actor(S["o"], S["m"])
        with torch.no_grad():
            q = self.critic.q_min(S["o"])
        H = entropy(p)
        aloss = -(h["alpha"] * H + (p * q).sum(-1)).mean()
        self.aopt.zero_grad(set_to_none=True)
        aloss.backward()
        self.aopt.step()
        with torch.no_grad():
            self._soft(self.actor, self.actor_t)
            self._soft(self.critic, self.critic_t)
        return closs.detach(), aloss.detach(), H.detach().mean()

    def update(self, b):
        if self.S is None:
            self._alloc(b)
        else:
            self._load(b)
        if not self.graph_on:
            out = self._core()
            self.updates += 1
            return out
        if self.g_upd is None:  # warm-up (real updates on this batch) on a side stream, then capture
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(3):
                    out = self._core()
                    self.updates += 1
            torch.cuda.current_stream().wait_stream(st)
            self.g_upd = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g_upd):
                self.g_out = self._core()
            return out
        self.g_upd.replay()
        self.updates += 1
        return self.g_out

    # ------------------------------------------------------------------ batch-1 action sampling on the GPU
    @torch.no_grad()
    def act(self, o, m, rng):
        """sample a ~ pi(s) with the current actor (training-time collection)"""
        if not self.graph_on:
            p = self.actor(torch.from_numpy(o)[None].to(self.dev), torch.from_numpy(m)[None].to(self.dev))[0]
            p = p.double().cpu().numpy()
        else:
            if self.g_act is None:
                self.a_o = torch.zeros(1, self.odim, device=self.dev)
                self.a_m = torch.ones(1, self.adim, dtype=torch.bool, device=self.dev)
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(3):
                        self.actor(self.a_o, self.a_m)
                torch.cuda.current_stream().wait_stream(st)
                self.g_act = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.g_act):
                    self.a_p = self.actor(self.a_o, self.a_m)
            self.a_o.copy_(torch.from_numpy(o)[None])
            self.a_m.copy_(torch.from_numpy(m)[None])
            self.g_act.replay()
            p = self.a_p[0].double().cpu().numpy()
        p = np.where(m, p, 0.0)
        return int(rng.choice(len(p), p=p / p.sum()))

    def state(self):
        return {"actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
                "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()}}


class D2SACPolicy:
    """CPU inference: sample (training without GPU) or argmax (test) of pi(s)"""

    def __init__(self, odim, adim, hp=None, state=None):
        h = dict(HP, **(hp or {}))
        self.actor = DiffusionActor(odim, adim, h["hidden"], h["t_dim"], h["T"], h["beta_min"], h["beta_max"])
        if state is not None:
            self.actor.load_state_dict(state)
        self.actor.eval()

    def load(self, state):
        self.actor.load_state_dict(state)

    @torch.no_grad()
    def act(self, o, m, greedy):
        p = self.actor(torch.from_numpy(o)[None], torch.from_numpy(m)[None])[0]
        if greedy:
            return int(torch.argmax(p).item())
        return int(torch.multinomial(p, 1).item())
