# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Exhaustive and random checks of the combinatorial statements in the discrete slot model: (a) Theorem 1, (b) the
admission with its upper bound (Proposition 1), (c) step augmentation (an extension that the final CoDA does not use).

Model: slots t = 1..H, capacity k per slot (k synchronous machines). Request j needs s_j unit jobs, in distinct
slots, all inside slots 1..D_j.

(a) Feasibility: max flow (truth; networkx preflow_push) vs the Horn-type condition
      for all t in {0..H}: sum_j max(0, s_j - max(0, D_j - t)) <= k t,   and s_j <= D_j;
    slot-greedy batching rules R1..R5; conservativeness of slot length tau(k) in continuous time.
(b) Admission: brute-force OPT (max flow, must-keep set R) vs Moore-Hodgson-Sidney on the aggregate constraint,
    MH + max-flow repair, Horn-aware MH, and MH + repair + refill (extra).
(c) Step augmentation: marginal-gain greedy vs exhaustive optimum, exact (flow) and aggregate constraints.

CPU only.
Times in the continuous check are integers in units of 0.1 ms (alpha = 18 ms, beta = 32.7 ms), so all
comparisons are exact.
"""
import argparse
import itertools
import json
import math
import os
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool

import networkx as nx
import numpy as np
from networkx.algorithms.flow import preflow_push

ALPHA, BETA = 180, 327                      # 0.1 ms units: T(r) = 18 ms + 32.7 ms * r
T_MEAS = {1: 507, 2: 837, 3: 1180, 4: 1463}  # data/timing_v100_s4.json, r requests = 2r latents (0.1 ms units)
RULES = ["R1", "R2", "R3", "R4", "R5"]
CONT = [(r, m, tf) for tf in ("lin", "meas") for r in ("R3", "R5") for m in ("real", "floor")]


def T_lin(r):
    return ALPHA + BETA * r


def T_meas(r):
    return T_MEAS[r]


TFUN = {"lin": T_lin, "meas": T_meas}


# ---------------------------------------------------------------- truth: max flow
def flow_value(k, s, D, idx):
    idx = list(idx)
    if not idx:
        return 0
    n = len(idx)
    H = max(D[j] for j in idx)
    G = nx.DiGraph()
    src, snk = -1, -2
    for a, j in enumerate(idx):
        G.add_edge(src, a, capacity=s[j])
        for t in range(1, D[j] + 1):
            G.add_edge(a, n + t, capacity=1)
    for t in range(1, H + 1):
        G.add_edge(n + t, snk, capacity=k)
    return nx.maximum_flow_value(G, src, snk, flow_func=preflow_push)


def feasible(k, s, D, idx):
    idx = list(idx)
    return flow_value(k, s, D, idx) == sum(s[j] for j in idx)


def horn(k, s, D, idx):
    """returns (t-condition over t = 0..H holds, self condition s_j <= D_j holds)"""
    idx = list(idx)
    if not idx:
        return True, True
    H = max(D[j] for j in idx)
    self_ok = all(s[j] <= D[j] for j in idx)
    for t in range(0, H + 1):
        need = 0
        for j in idx:
            r = s[j] - max(0, D[j] - t)
            if r > 0:
                need += r
        if need > k * t:
            return False, self_ok
    return True, self_ok


def agg_ok(k, s, D, idx):
    """aggregate (fluid) condition: s_j <= D_j and sum_{D_l <= t} s_l <= k t at every deadline t"""
    idx = list(idx)
    for j in idx:
        if s[j] > D[j]:
            return False
    for t in set(D[j] for j in idx):
        if sum(s[l] for l in idx if D[l] <= t) > k * t:
            return False
    return True


# ---------------------------------------------------------------- (a) slot-greedy rules
def rule_key(rule, t, rem, D):
    if rule == "R1":
        return lambda j: (D[j], j)
    if rule == "R2":
        return lambda j: (D[j], -rem[j], j)
    if rule == "R3":
        return lambda j: (D[j] - t + 1 - rem[j], D[j], j)
    if rule == "R4":
        return lambda j: (-rem[j], D[j], j)
    if rule == "R5":
        return lambda j: (D[j] - t + 1 - rem[j], -rem[j], j)
    raise ValueError(rule)


def sim_rule(rule, k, s, D):
    """returns (all on time, members per slot, finish slot per request)"""
    n = len(s)
    rem = list(s)
    fin = [0] * n
    members = []
    for t in range(1, max(D) + 1):
        cand = [j for j in range(n) if rem[j] > 0]
        if not cand:
            break
        cand.sort(key=rule_key(rule, t, rem, D))
        sel = cand[:k]
        members.append(len(sel))
        for j in sel:
            rem[j] -= 1
            if rem[j] == 0:
                fin[j] = t
        for j in range(n):
            if rem[j] > 0 and D[j] <= t:
                return False, members, fin
    return all(r == 0 for r in rem), members, fin


def replay_ok(k, D, members, fin, tf):
    """replay the discrete schedule with call time T(actual members); finish <= D_j tau(k) ?"""
    T = TFUN[tf]
    tau = T(k)
    cum = [0]
    for m in members:
        cum.append(cum[-1] + T(m))
    return all(cum[fin[j]] <= D[j] * tau for j in range(len(D)))


def sim_cont(rule, k, s, D, tf, mode):
    """continuous-time LLF batching: decisions at call ends, call time T(r) with r actual members.
    laxity in units of tau(k): real = (d_j - now)/tau - rem_j, floor = floor((d_j - now)/tau) - rem_j."""
    T = TFUN[tf]
    tau = T(k)
    n = len(s)
    d = [Dj * tau for Dj in D]
    rem = list(s)
    fin = [None] * n
    now = 0
    while True:
        cand = [j for j in range(n) if rem[j] > 0]
        if not cand:
            break
        if mode == "real":
            lax = {j: d[j] - now - rem[j] * tau for j in cand}          # tau * real laxity (same order)
        else:
            lax = {j: (d[j] - now) // tau - rem[j] for j in cand}
        if rule == "R3":
            key = lambda j: (lax[j], D[j], j)  # noqa: E731
        else:
            key = lambda j: (lax[j], -rem[j], j)  # noqa: E731
        sel = sorted(cand, key=key)[:k]
        now += T(len(sel))
        for j in sel:
            rem[j] -= 1
            if rem[j] == 0:
                fin[j] = now
    return all(fin[j] <= d[j] for j in range(n))


def eval_a(inst):
    k, s, D = inst
    n = len(s)
    idx = range(n)
    bits = 0
    ff = feasible(k, s, D, idx)
    ht, hs = horn(k, s, D, idx)
    bits |= int(ff) | (int(ht) << 1) | (int(hs) << 2)
    succ = {}
    for i, r in enumerate(RULES):
        ok, members, fin = sim_rule(r, k, s, D)
        succ[r] = (ok, members, fin)
        bits |= int(ok) << (3 + i)
    if ff:
        for i, (r, m, tf) in enumerate(CONT):
            bits |= int(sim_cont(r, k, s, D, tf, m)) << (8 + i)
        rep = True
        for r in RULES:
            ok, members, fin = succ[r]
            if ok:
                for tf in ("lin", "meas"):
                    rep = rep and replay_ok(k, D, members, fin, tf)
        bits |= int(rep) << 16
    return bits


# ---------------------------------------------------------------- (b) admission
def opt_admit(k, s, D, R, use_flow=True):
    n = len(s)
    Rs = set(R)
    others = [j for j in range(n) if j not in Rs]
    for size in range(len(others), -1, -1):
        for comb in itertools.combinations(others, size):
            S = sorted(list(R) + list(comb))
            if not agg_ok(k, s, D, S):
                continue                     # aggregate condition is necessary for feasibility
            if (not use_flow) or feasible(k, s, D, S):
                return len(S)
    return -1


def rm_key(s, D):
    return lambda l: (s[l], D[l], l)


def mh_agg(k, s, D, R):
    """Moore-Hodgson-Sidney on the aggregate constraint, must-keep set R"""
    Rs = set(R)
    order = sorted([j for j in range(len(s)) if s[j] <= D[j] or j in Rs], key=lambda j: (D[j], j))
    S, tot = [], 0
    for j in order:
        S.append(j)
        tot += s[j]
        while tot > k * D[j]:
            c = [l for l in S if l not in Rs]
            if not c:
                return None
            m = max(c, key=rm_key(s, D))
            S.remove(m)
            tot -= s[m]
    return sorted(S)


def repair(k, s, D, R, S):
    Rs = set(R)
    S = list(S)
    while not feasible(k, s, D, S):
        c = [l for l in S if l not in Rs]
        if not c:
            return None
        S.remove(max(c, key=rm_key(s, D)))
    return sorted(S)


def horn_mh(k, s, D, R):
    Rs = set(R)
    order = sorted([j for j in range(len(s)) if s[j] <= D[j] or j in Rs], key=lambda j: (D[j], j))
    S = []
    for j in order:
        S.append(j)
        while not feasible(k, s, D, S):
            c = [l for l in S if l not in Rs]
            if not c:
                return None
            S.remove(max(c, key=rm_key(s, D)))
    return sorted(S)


def refill(k, s, D, S):
    S = list(S)
    out = sorted([j for j in range(len(s)) if j not in S], key=lambda j: (s[j], D[j], j))
    for j in out:
        if feasible(k, s, D, S + [j]):
            S.append(j)
    return sorted(S)


def eval_b(inst):
    k, s, D, R = inst
    opt = opt_admit(k, s, D, R)
    opt_agg = opt_admit(k, s, D, R, use_flow=False)
    M = mh_agg(k, s, D, R)
    rep = repair(k, s, D, R, M)
    hm = horn_mh(k, s, D, R)
    rf = refill(k, s, D, rep)
    return [opt, opt_agg, len(M), len(rep), len(hm), len(rf)]


# ---------------------------------------------------------------- (c) step augmentation
def pava_inc(y):
    blocks = []
    for v in y:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2 = blocks.pop()
            v1, w1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    out = []
    for v, w in blocks:
        out += [v] * w
    return out


def concave_env(xs, ys):
    hull = []
    for p in zip(xs, ys):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (b[1] - a[1]) * (p[0] - a[0]) <= (p[1] - a[1]) * (b[0] - a[0]):
                hull.pop()
            else:
                break
        hull.append(p)
    hx = [h[0] for h in hull]
    hy = [h[1] for h in hull]
    return lambda x: float(np.interp(x, hx, hy))


def curve_q(quality_path):
    Q = json.load(open(quality_path))
    steps = sorted(int(x) for x in Q["steps"])
    curves = {}
    for name, key in (("clip", "clip"), ("cos", "cos_to_ref")):
        means = [float(np.mean(Q[key][str(st)])) for st in steps]
        iso = pava_inc(means)
        env = concave_env(steps, iso)
        curves[name] = {"means": means, "iso": iso, "Q": {st: env(st) for st in range(2, 51)}}
    maps = {"m1": (1, 1), "m2": (2, 0), "m3": (5, 0), "m4": (8, 2)}   # unit u -> c*u + b denoising steps
    qs = {}
    for cn, cv in curves.items():
        for mn, (c, b) in maps.items():
            qs[f"{cn}_{mn}"] = [0.0] + [cv["Q"][c * u + b] for u in range(1, 7)]
    return qs, curves


def rand_concave(rng):
    inc = sorted([rng.randint(0, 5) for _ in range(6)], reverse=True)
    q = [0.0]
    for v in inc:
        q.append(q[-1] + v)
    return q


def vec_feasible(k, D, V, exact):
    """V: M x n integer step vectors. exact: Horn condition over t = 0..H (equivalent to max flow by part (a));
    else aggregate condition."""
    Dv = np.array(D)
    ok = np.all(V <= Dv[None, :], axis=1)
    H = max(D)
    if exact:
        for t in range(0, H + 1):
            need = np.clip(V - np.maximum(0, Dv - t)[None, :], 0, None).sum(axis=1)
            ok &= need <= k * t
    else:
        for t in set(D):
            ok &= V[:, Dv <= t].sum(axis=1) <= k * t
    return ok


def greedy_steps(k, smin, D, Sbar, qv, exact):
    s = list(smin)
    n = len(s)
    active = [j for j in range(n) if s[j] < Sbar]
    chk = (lambda v: feasible(k, v, D, range(n))) if exact else (lambda v: agg_ok(k, v, D, range(n)))
    while active:
        j = max(active, key=lambda j: (qv[j][s[j] + 1] - qv[j][s[j]], -j))
        s2 = list(s)
        s2[j] += 1
        if chk(s2):
            s = s2
            if s[j] >= Sbar:
                active.remove(j)
        else:
            active.remove(j)
    return s, sum(qv[j][s[j]] for j in range(n))


def eval_c(inst):
    k, smin, D, Sbar, qsets = inst
    n = len(smin)
    rng_ = [range(smin[j], Sbar + 1) for j in range(n)]
    V = np.array(list(itertools.product(*rng_)), dtype=np.int64)
    res = {}
    for exact in (True, False):
        okm = vec_feasible(k, D, V, exact)
        Vf = V[okm]
        for name, qv in qsets.items():
            qa = np.array(qv)  # n x 7
            vals = qa[np.arange(n)[None, :], Vf].sum(axis=1)
            best = float(vals.max())
            arg = Vf[int(vals.argmax())].tolist()
            gs, gv = greedy_steps(k, smin, D, Sbar, qv, exact)
            arg_ok = feasible(k, arg, D, range(n)) if exact else agg_ok(k, arg, D, range(n))
            res[f"{'ex' if exact else 'ag'}:{name}"] = [best, gv, int(arg_ok), int(okm.sum())]
    return res


# ---------------------------------------------------------------- instance generation
def enum_types(smax=3, Dmax=6):
    return [(sv, Dv) for sv in range(1, smax + 1) for Dv in range(sv, Dmax + 1)]


def enum_a():
    T = enum_types()
    for k in range(1, 5):
        for n in range(1, 5):
            for tup in itertools.product(T, repeat=n):
                yield (k, [x[0] for x in tup], [x[1] for x in tup])


def enum_b_multisets():
    T = enum_types()
    for k in range(1, 5):
        for n in range(1, 5):
            for tup in itertools.combinations_with_replacement(T, n):
                yield (k, [x[0] for x in tup], [x[1] for x in tup])


def draw_sD(rng, nlo=2, nhi=7, smax=6, Hlo=4, Hhi=12):
    n = rng.randint(nlo, nhi)
    H = rng.randint(Hlo, Hhi)
    s = [rng.randint(1, min(smax, H)) for _ in range(n)]
    D = [rng.randint(sj, H) for sj in s]
    return s, D


def gen_a_random(rng, n_uniform, n_tight):
    out = []
    while len(out) < n_uniform:
        s, D = draw_sD(rng)
        out.append(("uniform", rng.randint(1, 4), s, D))
    m = 0
    while m < n_tight:
        s, D = draw_sD(rng)
        for k in range(1, 5):
            if agg_ok(k, s, D, range(len(s))) and feasible(k, s, D, range(len(s))):
                out.append(("tight", k, s, D))
                m += 1
                break
    return out


def draw_R(rng, k, s, D, p=0.4):
    n = len(s)
    for _ in range(20):
        R = [j for j in range(n) if rng.random() < p]
        if R and len(R) < n and agg_ok(k, s, D, R) and feasible(k, s, D, R):
            return R
    return None


def gen_b(rng, n_random, enum_on):
    out = []
    base = []
    while len(base) < n_random:
        s, D = draw_sD(rng)
        base.append(("random", rng.randint(1, 4), s, D))
    if enum_on:
        base += [("enum", k, s, D) for (k, s, D) in enum_b_multisets()]
    for src, k, s, D in base:
        out.append((src, "R0", k, s, D, []))
        R = draw_R(rng, k, s, D)
        if R is not None:
            out.append((src, "R1", k, s, D, R))
    return out


def gen_c(rng, n_inst, qcurves):
    out = []
    while len(out) < n_inst:
        n = rng.randint(2, 6)
        k = rng.randint(1, 4)
        H = rng.randint(4, 12)
        smin = [rng.randint(1, 3) for _ in range(n)]
        D = [rng.randint(sj, H) for sj in smin]
        Sbar = rng.randint(max(smin), 6)
        if not (agg_ok(k, smin, D, range(n)) and feasible(k, smin, D, range(n))):
            continue
        qsets = {name: [q] * n for name, q in qcurves.items()}
        qsets["rand_hom"] = [rand_concave(rng)] * n
        qsets["rand_het"] = [rand_concave(rng) for _ in range(n)]
        out.append((k, smin, D, Sbar, qsets))
    return out


# ---------------------------------------------------------------- driver
def size_key(k, s, D):
    return (len(s), sum(s), max(D), k, tuple(s), tuple(D))


def pmap(fn, items, procs, chunksize):
    with Pool(procs) as P:
        return P.map(fn, items, chunksize=chunksize)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quality", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = random.Random(a.seed)
    sc = dict(a_uni=300, a_tight=300, b_rand=200, b_enum=False, c=60) if a.smoke else \
        dict(a_uni=30000, a_tight=30000, b_rand=20000, b_enum=True, c=3000)
    summ = {"settings": {"seed": a.seed, "smoke": a.smoke, "scale": sc, "alpha_0.1ms": ALPHA, "beta_0.1ms": BETA,
                         "T_meas_0.1ms": T_MEAS, "networkx": nx.__version__, "numpy": np.__version__,
                         "python": sys.version.split()[0], "procs": a.procs}}

    # ---------------- (a)
    enum_list = [] if a.smoke else list(enum_a())
    if a.smoke:
        enum_list = [x for x in enum_a() if len(x[1]) <= 2]
    print(f"(a) enumeration instances {len(enum_list)}", flush=True)
    bits_enum = pmap(eval_a, enum_list, a.procs, 500)
    print(f"(a) enumeration done {time.time() - t0:.0f}s", flush=True)
    rand_a = gen_a_random(rng, sc["a_uni"], sc["a_tight"])
    bits_rand = pmap(eval_a, [(k, s, D) for _, k, s, D in rand_a], a.procs, 200)
    print(f"(a) random done ({len(rand_a)}) {time.time() - t0:.0f}s", flush=True)
    json.dump(bits_enum, open(os.path.join(a.out, "a_enum_bits.json"), "w"))
    with open(os.path.join(a.out, "a_random.jsonl"), "w") as f:
        for (g, k, s, D), b in zip(rand_a, bits_rand):
            f.write(json.dumps({"gen": g, "k": k, "s": s, "D": D, "bits": b}) + "\n")

    def a_stats(insts, bits):
        st = {"n": len(insts)}
        ff = [(b & 1) for b in bits]
        ht = [(b >> 1) & 1 for b in bits]
        hs = [(b >> 2) & 1 for b in bits]
        st["feasible"] = sum(ff)
        st["horn_t_vs_flow_mismatch"] = sum(1 for x, y in zip(ff, ht) if x != y)
        st["horn_t_and_self_vs_flow_mismatch"] = sum(1 for x, y, z in zip(ff, ht, hs) if x != (y & z))
        st["self_fail_but_t_ok"] = sum(1 for y, z in zip(ht, hs) if y and not z)
        st["rules"] = {}
        cex = {}
        for i, r in enumerate(RULES):
            fails = [inst for inst, b in zip(insts, bits) if (b & 1) and not ((b >> (3 + i)) & 1)]
            not_feas_but_ok = sum(1 for b in bits if not (b & 1) and ((b >> (3 + i)) & 1))
            byk = Counter(inst[0] for inst in fails)
            feask = Counter(inst[0] for inst, b in zip(insts, bits) if b & 1)
            fails.sort(key=lambda x: size_key(*x))
            st["rules"][r] = {"fail_on_feasible": len(fails), "fail_rate": len(fails) / max(1, st["feasible"]),
                              "fail_by_k": {kk: [byk.get(kk, 0), feask.get(kk, 0)] for kk in range(1, 5)},
                              "success_on_infeasible (must be 0)": not_feas_but_ok,
                              "minimal": [{"k": x[0], "s": x[1], "D": x[2]} for x in fails[:5]]}
            cex[r] = [[x[0], x[1], x[2]] for x in fails]
        st["continuous"] = {}
        for i, (r, m, tf) in enumerate(CONT):
            fails = [inst for inst, b in zip(insts, bits) if (b & 1) and not ((b >> (8 + i)) & 1)]
            fails.sort(key=lambda x: size_key(*x))
            st["continuous"][f"{r}_{m}_{tf}"] = {"fail_on_feasible": len(fails),
                                                 "minimal": [{"k": x[0], "s": x[1], "D": x[2]} for x in fails[:5]]}
            cex[f"cont_{r}_{m}_{tf}"] = [[x[0], x[1], x[2]] for x in fails]
        st["replay_fail (must be 0)"] = sum(1 for b in bits if (b & 1) and not ((b >> 16) & 1))
        return st, cex

    sa_enum, cex_enum = a_stats(enum_list, bits_enum)
    ra = [(k, s, D) for _, k, s, D in rand_a]
    sa_rand, cex_rand = a_stats(ra, bits_rand)
    sa_rand_by_gen = {}
    for g in ("uniform", "tight"):
        sel = [i for i, x in enumerate(rand_a) if x[0] == g]
        sa_rand_by_gen[g], _ = a_stats([ra[i] for i in sel], [bits_rand[i] for i in sel])
    summ["a"] = {"enumeration": sa_enum, "random": sa_rand, "random_by_generator": sa_rand_by_gen}
    json.dump({"enumeration": cex_enum, "random": cex_rand}, open(os.path.join(a.out, "a_counterexamples.json"), "w"))
    print(json.dumps({"a_enum": {r: sa_enum["rules"][r]["fail_on_feasible"] for r in RULES},
                      "a_rand": {r: sa_rand["rules"][r]["fail_on_feasible"] for r in RULES}}), flush=True)

    # ---------------- (b)
    binst = gen_b(rng, sc["b_rand"], sc["b_enum"])
    print(f"(b) instances {len(binst)} {time.time() - t0:.0f}s", flush=True)
    bres = pmap(eval_b, [(k, s, D, R) for _, _, k, s, D, R in binst], a.procs, 50)
    print(f"(b) done {time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(a.out, "b.jsonl"), "w") as f:
        for (src, rc, k, s, D, R), r in zip(binst, bres):
            f.write(json.dumps({"src": src, "rcase": rc, "k": k, "s": s, "D": D, "R": R,
                                "opt": r[0], "opt_agg": r[1], "mh_agg": r[2], "repair": r[3], "horn_mh": r[4],
                                "refill": r[5]}) + "\n")

    def b_stats(sel):
        st = {"n": len(sel)}
        st["mh_agg_eq_opt_agg"] = sum(1 for _, r in sel if r[2] == r[1])
        st["mh_agg_ge_opt"] = sum(1 for _, r in sel if r[2] >= r[0])
        st["mh_agg_minus_opt_hist"] = dict(sorted(Counter(r[2] - r[0] for _, r in sel).items()))
        for nm, ix in (("repair", 3), ("horn_mh", 4), ("refill", 5)):
            gaps = [r[0] - r[ix] for _, r in sel]
            st[f"opt_minus_{nm}_hist"] = dict(sorted(Counter(gaps).items()))
            st[f"{nm}_eq_opt"] = sum(1 for g in gaps if g == 0)
            st[f"{nm}_above_opt (must be 0)"] = sum(1 for g in gaps if g < 0)
            st[f"{nm}_mean_ratio_to_opt"] = float(np.mean([r[ix] / r[0] for _, r in sel if r[0] > 0])) if sel else None
            worst = sorted([(x, r) for x, r in sel if r[0] - r[ix] > 0],
                           key=lambda xr: (-(xr[1][0] - xr[1][ix]), size_key(xr[0][2], xr[0][3], xr[0][4])))
            st[f"{nm}_gap_examples"] = [{"k": x[2], "s": x[3], "D": x[4], "R": x[5], "opt": r[0], nm: r[ix]}
                                        for x, r in worst[:3]]
            mins = sorted([(x, r) for x, r in sel if r[0] - r[ix] > 0], key=lambda xr: size_key(xr[0][2], xr[0][3],
                                                                                               xr[0][4]))
            st[f"{nm}_minimal_gap"] = [{"k": x[2], "s": x[3], "D": x[4], "R": x[5], "opt": r[0], nm: r[ix]}
                                       for x, r in mins[:3]]
        return st

    pairs = list(zip(binst, bres))
    summ["b"] = {}
    for src in ("random", "enum"):
        for rc in ("R0", "R1"):
            sel = [(x, r) for x, r in pairs if x[0] == src and x[1] == rc]
            if sel:
                summ["b"][f"{src}_{rc}"] = b_stats(sel)
    summ["b"]["all"] = b_stats(pairs)
    print(json.dumps({kk: [v["n"], v["mh_agg_ge_opt"], v["repair_eq_opt"], v["horn_mh_eq_opt"]]
                      for kk, v in summ["b"].items()}), flush=True)

    # ---------------- (c)
    qcurves, curves = curve_q(a.quality)
    summ["c_curves"] = {nm: {"means": cv["means"], "iso": cv["iso"]} for nm, cv in curves.items()}
    summ["c_q_unit"] = qcurves
    cinst = gen_c(rng, sc["c"], qcurves)
    print(f"(c) instances {len(cinst)} {time.time() - t0:.0f}s", flush=True)
    cres = pmap(eval_c, cinst, a.procs, 10)
    print(f"(c) done {time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(a.out, "c.jsonl"), "w") as f:
        for (k, smin, D, Sbar, qsets), r in zip(cinst, cres):
            f.write(json.dumps({"k": k, "smin": smin, "D": D, "Sbar": Sbar,
                                "q": {kk: v for kk, v in qsets.items() if kk.startswith("rand")}, "res": r}) + "\n")
    cst = {}
    for key in cres[0].keys():
        diffs = [r[key][0] - r[key][1] for r in cres]
        cst[key] = {"n": len(cres), "greedy_eq_opt": sum(1 for d in diffs if abs(d) <= 1e-9),
                    "max_opt_minus_greedy": max(diffs), "argmax_flow_or_agg_ok": sum(r[key][2] for r in cres)}
        bad = [(inst, r[key]) for inst, r in zip(cinst, cres) if r[key][0] - r[key][1] > 1e-9]
        cst[key]["examples"] = [{"k": i[0], "smin": i[1], "D": i[2], "Sbar": i[3], "opt": v[0], "greedy": v[1]}
                                for i, v in bad[:3]]
    summ["c"] = cst
    summ["c_total"] = {"exact_all_equal": all(v["greedy_eq_opt"] == v["n"] for kk, v in cst.items()
                                              if kk.startswith("ex:")),
                       "agg_all_equal": all(v["greedy_eq_opt"] == v["n"] for kk, v in cst.items()
                                            if kk.startswith("ag:"))}
    print(json.dumps(summ["c_total"]), flush=True)
    summ["elapsed_s"] = time.time() - t0
    json.dump(summ, open(os.path.join(a.out, "check_summary.json"), "w"), indent=1)
    print(f"DONE check {summ['elapsed_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
