# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Exact feasibility of step-level batching for a fixed batch size k (Theorem 1, slot units).

Slots t = 1, 2, ... of length tau(k); slot capacity k; request j needs rem_j unit jobs in distinct slots within 1..D_j.
Feasible iff for every t in {0} u {D_j}:  sum_{D_l <= t} rem_l + sum_{D_l > t} (rem_l - (D_l - t))^+ <= k t
(equal to the max-flow condition of Theorem 1(a), checked at the concave breakpoints only).
flow_assign solves the same problem as a max flow on slot intervals (McNaughton inside an interval) and returns the
requests served in slot 1; it is used by the "flow" batching rule and by the unit tests.
"""
import numpy as np


def horn_ok(rem, D, k):
    n = len(rem)
    if n == 0:
        return True
    for r_, D_ in zip(rem, D):
        if r_ > (D_ if D_ > 0 else 0):  # t = 0
            return False
    if n <= 16:
        for t in set(D):
            if t <= 0:
                continue
            s = 0
            for r_, D_ in zip(rem, D):
                if D_ <= t:
                    s += r_
                else:
                    x = r_ - D_ + t
                    if x > 0:
                        s += x
            if s > k * t:
                return False
        return True
    r = np.asarray(rem, np.int64)
    Dv = np.asarray(D, np.int64)
    t = np.unique(Dv)
    t = t[t > 0]
    f = np.minimum(np.maximum(r[None, :] - Dv[None, :] + t[:, None], 0), r[None, :]).sum(1)
    return bool((f <= k * t).all())


def horn_excess(rem, D, k):
    """max over t in {0} u {D_j} of (left side - k t); <= 0 iff feasible (diagnostics)"""
    r = np.asarray(rem, np.int64)
    Dv = np.asarray(D, np.int64)
    if r.size == 0:
        return 0
    t = np.unique(np.concatenate(([0], Dv[Dv > 0])))
    f = np.minimum(np.maximum(r[None, :] - Dv[None, :] + t[:, None], 0), r[None, :]).sum(1)
    return int((f - k * t).max())


class _Dinic:
    def __init__(self, n):
        self.g = [[] for _ in range(n)]

    def add(self, u, v, c):
        self.g[u].append([v, c, len(self.g[v])])
        self.g[v].append([u, 0, len(self.g[u]) - 1])
        return u, len(self.g[u]) - 1

    def maxflow(self, s, t):
        flow = 0
        n = len(self.g)
        while True:
            lvl = [-1] * n
            lvl[s] = 0
            q = [s]
            for u in q:
                for v, c, _ in self.g[u]:
                    if c > 0 and lvl[v] < 0:
                        lvl[v] = lvl[u] + 1
                        q.append(v)
            if lvl[t] < 0:
                return flow
            it = [0] * n

            def dfs(u, f):
                if u == t:
                    return f
                while it[u] < len(self.g[u]):
                    e = self.g[u][it[u]]
                    v, c, rev = e
                    if c > 0 and lvl[v] == lvl[u] + 1:
                        got = dfs(v, min(f, c))
                        if got > 0:
                            e[1] -= got
                            self.g[v][rev][1] += got
                            return got
                    it[u] += 1
                return 0

            while True:
                f = dfs(s, 1 << 60)
                if f == 0:
                    break
                flow += f


def flow_assign(rem, D, k):
    """returns (feasible, set of request indices served in slot 1 by one max-flow solution)"""
    n = len(rem)
    if n == 0:
        return True, set()
    bounds = sorted(set([1] + [int(x) for x in D if x > 1]))
    ivs, prev = [], 0
    for b in bounds:
        ivs.append((b, b - prev))
        prev = b
    m = len(ivs)
    s, t = 0, n + m + 1
    G = _Dinic(n + m + 2)
    slot1 = {}
    for j in range(n):
        if rem[j] > 0:
            G.add(s, 1 + j, int(rem[j]))
        for i, (b, L) in enumerate(ivs):
            if D[j] >= b:
                ref = G.add(1 + j, 1 + n + i, L)
                if i == 0:
                    slot1[j] = ref
    for i, (b, L) in enumerate(ivs):
        G.add(1 + n + i, t, k * L)
    f = G.maxflow(s, t)
    ok = f == sum(int(x) for x in rem)
    used = set()
    for j, (u, idx) in slot1.items():
        if G.g[u][idx][1] == 0:  # the unit-capacity edge to slot 1 is saturated
            used.add(j)
    return ok, used
