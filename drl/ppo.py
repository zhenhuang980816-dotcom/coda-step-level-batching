# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""PPO baseline following Wu J., Zhuang X., Tang M., Gao L., QoE-Aware Offloading and Resource Allocation for
MEC-Empowered AIGC Services, IEEE TMC 24(10), 2025 (SL-PPO, Section V-A/B, Algorithm 1, Fig. 6, Table III).

From the paper: actor FC-tanh, FC-tanh, FC (hidden [64, 64]); critic FC-ReLU, FC-ReLU, FC (hidden [64, 64]); Adam,
learning rates 1e-4 (actor) and 1e-4 (critic); clipped surrogate (44) with GAE (42); critic loss (V - R)^2 (45);
replay buffer B = 1024, then E2 = 10 updates, each on D = 128 transitions sampled at random from the buffer, then the
buffer is cleared; E1 = 2000 episodes. Not given in the paper, PPO defaults of Schulman et al. 2017 fixed before any
run: gamma = 0.99, GAE parameter 0.95, clip 0.2, no entropy bonus (none in (44)), advantages normalised over the
buffer. The paper's actor ends with a sigmoid for its mixed action; here the action is one categorical choice, so the
last layer gives logits and a (masked) softmax. Actions are sampled during training and taken as argmax at test.
The paper's reward is the task utility returned when the task completes; here the per-step reward of the environment
(requests completed on time), which is the utility of the on-time objective.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9
HP = {"lr_actor": 1e-4, "lr_critic": 1e-4, "hidden": 64, "B": 1024, "D": 128, "E2": 10, "gamma": 0.99, "lam": 0.95,
      "clip": 0.2, "episodes": 2000, "adv_norm": True, "ent_coef": 0.0}
# variant ppoent: ent_coef = 0.01, the entropy coefficient of the PPO paper's discrete-action (Atari) runs


class Actor(nn.Module):
    def __init__(self, odim, adim, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(odim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, adim))

    def forward(self, o, m):
        return self.net(o).masked_fill(~m, NEG)


class Critic(nn.Module):
    def __init__(self, odim, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(odim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, o):
        return self.net(o).squeeze(-1)


class PPO:
    def __init__(self, odim, adim, hp=None, seed=0):
        self.hp = dict(HP, **(hp or {}))
        h = self.hp
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.actor, self.critic = Actor(odim, adim, h["hidden"]), Critic(odim, h["hidden"])
        self.aopt = torch.optim.Adam(self.actor.parameters(), lr=h["lr_actor"])
        self.copt = torch.optim.Adam(self.critic.parameters(), lr=h["lr_critic"])
        B = h["B"]
        self.o = np.zeros((B, odim), np.float32)
        self.m = np.zeros((B, adim), bool)
        self.a = np.zeros(B, np.int64)
        self.lp = np.zeros(B, np.float32)
        self.v = np.zeros(B, np.float32)
        self.r = np.zeros(B, np.float32)
        self.d = np.zeros(B, np.float32)
        self.n = 0
        self.updates = 0

    @torch.no_grad()
    def act(self, o, m):
        ot, mt = torch.from_numpy(o)[None], torch.from_numpy(m)[None]
        logits = self.actor(ot, mt)[0]
        p = F.softmax(logits, -1)
        a = int(torch.multinomial(p, 1).item())
        return a, float(torch.log(p[a].clamp_min(1e-30)).item()), float(self.critic(ot)[0].item())

    @torch.no_grad()
    def value(self, o):
        return float(self.critic(torch.from_numpy(o)[None])[0].item())

    def store(self, o, m, a, lp, v, r, d):
        i = self.n
        self.o[i], self.m[i], self.a[i], self.lp[i], self.v[i], self.r[i], self.d[i] = o, m, a, lp, v, r, float(d)
        self.n += 1
        return self.n >= self.hp["B"]

    def update(self, last_v):
        h = self.hp
        B = self.n
        adv = np.zeros(B, np.float32)
        g = 0.0
        for t in reversed(range(B)):
            nonterm = 1.0 - self.d[t]
            nv = last_v if t == B - 1 else self.v[t + 1]
            delta = self.r[t] + h["gamma"] * nv * nonterm - self.v[t]
            g = delta + h["gamma"] * h["lam"] * nonterm * g
            adv[t] = g
        ret = adv + self.v[:B]
        if h["adv_norm"]:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        O, M, A = torch.from_numpy(self.o[:B]), torch.from_numpy(self.m[:B]), torch.from_numpy(self.a[:B])
        LP, ADV, RET = torch.from_numpy(self.lp[:B]), torch.from_numpy(adv), torch.from_numpy(ret.astype(np.float32))
        al = cl = 0.0
        for _ in range(h["E2"]):
            idx = torch.from_numpy(self.rng.choice(B, size=min(h["D"], B), replace=False))
            lsm = F.log_softmax(self.actor(O[idx], M[idx]), -1)
            logp = lsm.gather(1, A[idx][:, None]).squeeze(1)
            ratio = torch.exp(logp - LP[idx])
            s1 = ratio * ADV[idx]
            s2 = torch.clamp(ratio, 1.0 - h["clip"], 1.0 + h["clip"]) * ADV[idx]
            aloss = -torch.min(s1, s2).mean()
            if h["ent_coef"]:
                aloss = aloss - h["ent_coef"] * (-(lsm.exp() * lsm).sum(-1)).mean()
            self.aopt.zero_grad(set_to_none=True)
            aloss.backward()
            self.aopt.step()
            closs = ((self.critic(O[idx]) - RET[idx]) ** 2).mean()
            self.copt.zero_grad(set_to_none=True)
            closs.backward()
            self.copt.step()
            al += float(aloss.item())
            cl += float(closs.item())
        self.n = 0
        self.updates += 1
        return al / h["E2"], cl / h["E2"]

    def state(self):
        return {"actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
                "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()}}


class PPOPolicy:
    def __init__(self, odim, adim, hp=None, state=None):
        h = dict(HP, **(hp or {}))
        self.actor = Actor(odim, adim, h["hidden"])
        if state is not None:
            self.actor.load_state_dict(state)
        self.actor.eval()

    def load(self, state):
        self.actor.load_state_dict(state)

    @torch.no_grad()
    def act(self, o, m, greedy):
        logits = self.actor(torch.from_numpy(o)[None], torch.from_numpy(m)[None])[0]
        if greedy:
            return int(torch.argmax(logits).item())
        return int(torch.multinomial(F.softmax(logits, -1), 1).item())
