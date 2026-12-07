# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Gao S., Yang P., Kong Y., Lyu F., Zhang N., IEEE TMC 24(10):11137-11150, 2025, implemented from the description in
the paper.

Original: M models sharing compute f (Theorem 1 closed-form shares), task flows per device with Poisson rate lambda_i,
per-flow model x and step count z from a set K, M/M/1 service and downlink queues (eqs. 1-11), utility
w1 S_i - w2 D_i averaged over flows (eqs. 15-16), solved by MCTS with simulated annealing (Algorithm 1); no batching.
Single model (2.6): model choice and compute shares degenerate (M = 1, gamma = 1). Flows are the request classes:
T1 three flows (tiers), T2 six (tier x interactive/normal), lambda_f = true rate x class probability (lambda known, as
in the paper); K_f = {8, 10, 12, 15, 20, 25, 30, 40, 50} with z_f >= s_min; xi_f = z_f T(1) + delta + TE(1);
rho = sum lambda_f xi_f, E[S] = rho / sum lambda_f, waiting rho E[S] / (1 - rho), downlink M/M/1 with R = B E[eta]
and the mean image size; S_f = q(z_f) on the CLIP scale (image cosine x 100); rho >= 1 gives -inf.
reward "orig": mean_f (w1 S_f - w2 D_f); "OT": sum_f lambda_f P_f(on time) / sum lambda_f + mu mean_f S_f with
P_f = 1 - rho exp(-(1 - rho) x / E[S]) at x = mean relative deadline - xi_f - d_r (0 if x < 0).
MCTS + annealing completed as in the specification (K_m = 1600, c = sqrt 2 on normalised rewards, |S| = 4 neighbours
per expansion, e0 = 1, beta = 0.995, T_min = 1e-3, A0 = all tiers at s_min, best solution kept); every solution is
also checked against exhaustive search (216 combinations in T1, 46,656 in T2) and the exhaustive optimum is used when
MCTS falls short (gap reported). With true constant rates the table is the same in every 60 s slot, so it is computed
once per run. Execution: batch 1, non-preemptive, FCFS or EDF, drop none / expired / alone.
"""
import itertools
import math

import numpy as np

from .edget2i import Batch1
from .base import Decision

STEPSET = (8, 10, 12, 15, 20, 25, 30, 40, 50)
_CACHE = {}


def flows_of(sc, lam):
    tiers, pt = list(sc["smin"]), list(sc["psmin"])
    dl = sc["deadline"]
    if dl["type"] == "uniform":
        cls = [(False, 1.0, 0.5 * (dl["lo"] + dl["hi"]))]
    else:
        p = float(dl["p_inter"])
        cls = [(True, p, 0.5 * sum(dl["inter"])), (False, 1.0 - p, 0.5 * sum(dl["normal"]))]
    out = []
    for s, ps in zip(tiers, pt):
        for inter, pc, dbar in cls:
            out.append({"smin": int(s), "inter": inter, "lam": lam * ps * pc, "dbar": dbar,
                        "K": [z for z in STEPSET if z >= s]})
    return out


def solve(m, qtab, scale, sc, lam, cbar, reward="orig", w1=0.7, w2=0.1, mu=1e-6, Km=1600, c=math.sqrt(2.0), nS=4,
          e0=1.0, beta=0.995, tmin=1e-3, seed=0, exhaustive=True):
    """returns (z per flow, info) for the class flows of scenario sc at total rate lam"""
    fl = flows_of(sc, lam)
    T1, dec, te1 = m.Tl[1], m.t_dec1, m.TE(1)
    lam_f = [f["lam"] for f in fl]
    lt = sum(lam_f)
    R = sc["bw"] * 0.5 * (sc["eta"][0] + sc["eta"][1])
    rho_r = lt * cbar / R
    mu_r = R / cbar
    dr = 1.0 / (mu_r * (1.0 - rho_r)) + 1.0 / mu_r if rho_r < 1 else float("inf")
    S = {z: scale * float(qtab[z]) for z in STEPSET}
    memo = {}

    def r(z):
        if z in memo:
            return memo[z]
        xi = [zz * T1 + dec + te1 for zz in z]
        rho = sum(l * x for l, x in zip(lam_f, xi))
        if rho >= 1.0 or not math.isfinite(dr):
            v = -math.inf
        else:
            es = rho / lt
            dw = rho * es / (1.0 - rho)
            if reward == "orig":
                v = sum(w1 * S[zz] - w2 * (dw + x + dr) for zz, x in zip(z, xi)) / len(z)
            else:
                pon = 0.0
                for f, x, l in zip(fl, xi, lam_f):
                    xx = f["dbar"] - x - dr
                    pon += l * (0.0 if xx < 0 else 1.0 - rho * math.exp(-(1.0 - rho) * xx / es))
                v = pon / lt + mu * sum(S[zz] for zz in z) / len(z)
        memo[z] = v
        return v

    rng = np.random.default_rng(seed)
    A0 = tuple(f["K"][0] for f in fl)
    root = {"z": A0, "n": 1, "W": 0.0, "ch": []}
    best_z, best_r = A0, r(A0)
    lo = hi = best_r if math.isfinite(best_r) else None
    e = e0

    def norm(v):
        if not math.isfinite(v) or lo is None or hi <= lo:
            return 0.0 if not math.isfinite(v) else 0.5
        return (v - lo) / (hi - lo)

    for _ in range(Km):
        path = [root]
        node = root
        while node["ch"]:
            lnn = math.log(max(node["n"], 1))
            node = max(node["ch"], key=lambda ch: ch["W"] / ch["n"] + c * math.sqrt(lnn / ch["n"]))
            path.append(node)
        rz = r(node["z"])
        for _ in range(nS):
            f = int(rng.integers(0, len(fl)))
            K = fl[f]["K"]
            i = K.index(node["z"][f])
            step = 1 if rng.random() < 0.5 else -1
            if not 0 <= i + step < len(K):
                step = -step
            if not 0 <= i + step < len(K):
                continue
            zz = list(node["z"])
            zz[f] = K[i + step]
            zz = tuple(zz)
            rv = r(zz)
            if math.isfinite(rv):
                lo = rv if lo is None else min(lo, rv)
                hi = rv if hi is None else max(hi, rv)
            else:
                continue
            if rv >= rz or rng.random() < math.exp((norm(rv) - norm(rz)) / e):
                rn = norm(rv)
                node["ch"].append({"z": zz, "n": 1, "W": rn, "ch": []})
                for p in path:
                    p["n"] += 1
                    p["W"] += rn
                if rv > best_r:
                    best_z, best_r = zz, rv
        e = max(e * beta, tmin)
    info = {"mcts_r": best_r, "mcts_z": list(best_z), "evals": len(memo)}
    z = best_z
    if exhaustive:
        opt_z, opt_r = None, -math.inf
        for zz in itertools.product(*[f["K"] for f in fl]):
            v = r(zz)
            if v > opt_r:
                opt_z, opt_r = zz, v
        gap = (opt_r - best_r) if math.isfinite(opt_r) and math.isfinite(best_r) else (0.0 if opt_r == best_r else math.inf)
        info.update({"opt_r": opt_r, "opt_z": list(opt_z) if opt_z else None, "gap": gap,
                     "used": "exhaustive" if gap > 1e-6 else "mcts", "combos": int(np.prod([len(f["K"]) for f in fl]))})
        if gap > 1e-6 and opt_z is not None:
            z = opt_z
    if math.isfinite(r(z)):
        xi = [zz * T1 + dec + te1 for zz in z]
        rho = sum(l * x for l, x in zip(lam_f, xi))
        es = rho / lt
        info["est_delay"] = sum(l * (rho * es / (1 - rho) + x + dr) for l, x in zip(lam_f, xi)) / lt
        info["rho"] = rho
    info["mean_steps"] = sum(l * zz for l, zz in zip(lam_f, z)) / lt
    info["flows"] = [{"smin": f["smin"], "inter": f["inter"], "lam": f["lam"], "z": zz} for f, zz in zip(fl, z)]
    return list(z), info


class GaoS(Batch1):
    name = "GAO"
    needs_ctx = True

    def __init__(self, reward="orig", w1=0.7, w2=0.1, order="fcfs", drop="none", qmetric="clip", mu=1e-6, ctx=None,
                 Km=1600, exhaustive=True):
        self.reward, self.w1, self.w2, self.drop, self.qmetric, self.mu = reward, float(w1), float(w2), drop, qmetric, mu
        self.order = "arrival" if order == "fcfs" else "deadline"
        self.ctx, self.Km, self.exhaustive = ctx or {}, int(Km), exhaustive

    def reset(self, st):
        sc, lam = self.ctx["scen"], float(self.ctx["lam"])
        cbar = float(self.ctx.get("cbar", 79.66 * 1024 * 8))
        key = (sc["name"], round(lam, 6), self.reward, self.w2 if self.reward == "orig" else None, self.qmetric,
               self.Km, cbar, tuple(st.m.Tl[:2]))
        if key not in _CACHE:
            scale = 1.0 if self.qmetric == "clip" else 100.0
            seed = sum(ord(ch) for ch in str(key)) % (2 ** 31)
            _CACHE[key] = solve(st.m, st.qual.tab[self.qmetric], scale, sc, lam, cbar, self.reward, self.w1, self.w2,
                                self.mu, Km=self.Km, seed=seed, exhaustive=self.exhaustive)
        z, self.info = _CACHE[key]
        self.table = {(f["smin"], f["inter"]): f["z"] for f in self.info["flows"]}
        self.cur = None

    def on_arrival(self, st, j):
        key = (st.smin[j], bool(st.inter[j]))
        if key not in self.table:
            key = (st.smin[j], False)
        return Decision(targets={j: max(self.table.get(key, st.smin[j]), st.smin[j])})

    def decide(self, st):
        return self._b1(st)

    def stats(self):
        i = self.info
        return {k: i.get(k) for k in ("mcts_r", "opt_r", "gap", "used", "mean_steps", "est_delay", "rho", "combos")} | \
            {"table": {f"{s}/{int(it)}": z for (s, it), z in self.table.items()}}
