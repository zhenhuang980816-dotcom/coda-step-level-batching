# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Schemes A, A' (C with k = 1), B, C, D, E, ported from the first rough-estimate script (same expressions, same order
of operations, so that a regression reproduces the rough estimate exactly).
  A  no batching, non-preemptive EDF; drops requests that cannot finish even alone (except the one in service)
  B  ORCA-style iteration-level continuous batching: all queued requests in arrival order, at most 32
  C  the k earliest deadlines; D = C + fluid admission (headroom eta) + per-call drop at the current batch speed
  E  adaptive batch size by the fluid test (mode max / min), admission if some k keeps everybody feasible
Drop rule of B, C: "expired" (only when the downlink alone would miss) or "alone" (cannot finish even alone).
"""
import numpy as np

from .base import BMAX, Base, Decision, alone_ok

KGRID = [1, 2, 3, 4, 6, 8, 12, 16, 32]


def fluid_counts(st, ids, klist, eta):
    """fluid_counts of the rough estimate: number of requests passing own-speed and cumulative-work tests for each k"""
    m = st.m
    now, d, tx, started, tgt, done = st.now, st.d, st.tx, st.started, st.tgt, st.done
    nn = len(ids)
    remv = np.fromiter((tgt[j] - done[j] for j in ids), float, nn)
    bud = np.fromiter((d[j] - now - tx[j] - m.t_dec1 - (0.0 if started[j] else m.TE(1)) for j in ids), float, nn)
    kl = np.minimum(np.asarray(klist), nn)
    tau = m.Tarr[kl]
    c = tau / kl
    own = remv[None, :] * tau[:, None] <= bud[None, :] + 1e-9
    cum = (c[:, None] * np.cumsum(remv)[None, :] + m.t_dec1 * np.arange(nn)[None, :]) / eta <= bud[None, :] + 1e-9
    return (own & cum).sum(1)


def _split(st, rule):
    keep, drops = [], []
    if rule == "expired":
        for j in st.Q:
            (keep if st.now + st.tx[j] <= st.d[j] else drops).append(j)
    else:
        for j in st.Q:
            (keep if alone_ok(st, j) else drops).append(j)
    return keep, drops


class SchedA(Base):
    name = "A"

    def reset(self, st):
        self.cur = None

    def decide(self, st):
        if self.cur is not None and not st.inq[self.cur]:
            self.cur = None
        keep, drops = [], []
        for j in st.Q:
            (keep if (j == self.cur or alone_ok(st, j)) else drops).append(j)
        if not keep:
            return Decision(drop=drops)
        if self.cur is None:
            self.cur = keep[0]
        return Decision(batch=[self.cur], drop=drops, k=1)


class SchedB(Base):
    name = "B"
    order = "arrival"

    def __init__(self, drop="alone"):
        self.drop = drop

    def decide(self, st):
        keep, drops = _split(st, self.drop)
        if not keep:
            return Decision(drop=drops)
        return Decision(batch=keep[:BMAX], drop=drops, k=BMAX)


class SchedC(Base):
    name = "C"

    def __init__(self, k=4, drop="alone"):
        self.k, self.drop = int(k), drop

    def decide(self, st):
        keep, drops = _split(st, self.drop)
        if not keep:
            return Decision(drop=drops)
        return Decision(batch=keep[:self.k], drop=drops, k=self.k)


class SchedD(Base):
    name = "D"

    def __init__(self, k=4, eta=1.0):
        self.k, self.eta = int(k), float(eta)

    def on_arrival(self, st, i):
        cnt = fluid_counts(st, st.Q, [self.k], self.eta)
        if cnt.max() < len(st.Q):
            return Decision(reject=[i])
        return None

    def decide(self, st):
        Q = st.Q
        tau = st.T[min(len(Q), self.k)]
        keep, drops = [], []
        for j in Q:
            ok = st.now + (st.tgt[j] - st.done[j]) * tau + st.dec + (0.0 if st.started[j] else st.te1) + st.tx[j] <= st.d[j] + 1e-9
            (keep if ok else drops).append(j)
        if not keep:
            return Decision(drop=drops)
        return Decision(batch=keep[:self.k], drop=drops, k=self.k)


class SchedE(Base):
    name = "E"

    def __init__(self, mode="max", eta=1.0):
        self.mode, self.eta = mode, float(eta)

    @staticmethod
    def _kl(nn):
        return sorted(set([x for x in KGRID if x < nn] + [min(nn, BMAX)]))

    def on_arrival(self, st, i):
        cnt = fluid_counts(st, st.Q, self._kl(len(st.Q)), self.eta)
        if cnt.max() < len(st.Q):
            return Decision(reject=[i])
        return None

    def decide(self, st):
        keep, drops = _split(st, "alone")
        if not keep:
            return Decision(drop=drops)
        nn = len(keep)
        if nn == 1:
            kk = 1
        else:
            kl = self._kl(nn)
            cnt = fluid_counts(st, keep, kl, self.eta)
            full = [kl[t] for t in range(len(kl)) if cnt[t] == nn]
            if full:
                kk = max(full) if self.mode == "max" else min(full)
            else:
                best = cnt.max()
                cand = [kl[t] for t in range(len(kl)) if cnt[t] == best]
                kk = max(cand) if self.mode == "max" else min(cand)
        return Decision(batch=keep[:kk], drop=drops, k=kk)
