# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-06
"""Unit tests on hand-checkable instances of the simulator. Run: python tests/test_units.py
Synthetic GPU: T(r) = 0.125 (1 + r) s (T(1) = 0.25, T(2) = 0.375, T(3) = 0.5, T(4) = 0.625, exact in binary),
no decode, no text encoding, no downlink time. The expected call sequences are derived by hand."""
import os
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from engine import run  # noqa: E402
from model import Model, Quality  # noqa: E402
from policies.bdroll import BDRoll  # noqa: E402
from policies.edget2i import EdgeT2I  # noqa: E402
from policies.gao import GaoS, solve  # noqa: E402
from workload import scenario  # noqa: E402
from policies.coda import CoDA  # noqa: E402
from policies.fluid_f import SchedF  # noqa: E402
from policies.horn import flow_assign, horn_ok  # noqa: E402
from policies.rules import SchedA, SchedB, SchedC, SchedD, SchedE  # noqa: E402
from policies.ts import TS  # noqa: E402

M = Model(synth={"alpha": 0.125, "beta": 0.125, "dec": 0.0, "te16": 0.0})
QT = {2: 0.0, 4: 0.5, 8: 0.75, 16: 0.875, 50: 0.9}
Q = Quality(table={"clip": QT, "cos": QT})
DATA = os.path.join(os.path.dirname(HERE), "..", "data")


def trace(a, s, d, inter=None):
    n = len(a)
    return {"a": np.array(a, float), "d": np.array(d, float), "s": np.array(s, int), "tx": np.zeros(n),
            "inter": np.array(inter or [False] * n, bool), "L": np.zeros(n), "eta": np.ones(n)}


def calls(res):
    out, pos = [], 0
    for nb in res["calls"]["nb"]:
        out.append(res["calls"]["mem"][pos:pos + nb])
        pos += nb
    return out


def go(tr, sched, dl="edf"):
    return run(M, tr, sched, dl_mode=dl, qual=Q, seed_key=(9, 9, 9))


def expect(name, got, want):
    if got != want:
        raise AssertionError(f"{name}: got {got}, want {want}")


S1 = trace([0, 0, 0], [2, 2, 2], [0.6, 1.2, 2.4])
S2 = trace([0, 0, 0, 0], [2, 2, 2, 2], [1.2, 1.2, 1.2, 1.2])
S3 = trace([0], [2], [2.0])


def t_s1_A():
    r = go(S1, SchedA())
    expect("calls", calls(r), [[0], [0], [1], [1], [2], [2]])
    expect("gen", r["req"]["gen"], [0.5, 1.0, 1.5])
    expect("ontime", r["req"]["ontime"], [1, 1, 1])


def t_s1_B():
    r = go(S1, SchedB(drop="expired"))
    expect("calls expired", calls(r), [[0, 1, 2], [0, 1, 2]])
    expect("ontime expired", r["req"]["ontime"], [0, 1, 1])
    expect("status", r["req"]["status"], ["late", "ontime", "ontime"])
    r = go(S1, SchedB(drop="alone"))
    expect("calls alone", calls(r), [[0, 1, 2], [1, 2]])
    expect("status alone", r["req"]["status"], ["dropped", "ontime", "ontime"])


def t_s1_C2():
    r = go(S1, SchedC(k=2, drop="alone"))
    expect("calls", calls(r), [[0, 1], [1, 2], [2]])
    expect("status", r["req"]["status"], ["dropped", "ontime", "ontime"])
    expect("gen", r["req"]["gen"], [None, 0.75, 1.0])


def t_s1_coda():
    for nm, sc in (("M12", CoDA(m2=True, m3=False)), ("M1", CoDA(m2=False, m3=False)),
                   ("M12-defer", CoDA(m2=True, m3=False, treat="defer"))):
        r = go(S1, sc)
        expect(nm + " calls", calls(r), [[0], [0], [1], [1, 2], [2]])
        expect(nm + " k", r["calls"]["k"], [1, 1, 1, 2, 1])
        expect(nm + " gen", r["req"]["gen"], [0.5, 1.125, 1.375])
        expect(nm + " ontime", r["req"]["ontime"], [1, 1, 1])


def t_s2():
    r = go(S2, SchedA())
    expect("A calls", calls(r), [[0], [0], [1], [1]])
    expect("A status", r["req"]["status"], ["ontime", "ontime", "dropped", "dropped"])
    r = go(S2, SchedB(drop="alone"))
    expect("B calls", calls(r), [[0, 1, 2, 3], [0, 1, 2, 3]])
    expect("B ontime", r["req"]["ontime"], [0, 0, 0, 0])
    r = go(S2, SchedC(k=3, drop="alone"))
    expect("C3 calls", calls(r), [[0, 1, 2], [0, 1, 2]])
    expect("C3 status", r["req"]["status"], ["ontime", "ontime", "ontime", "dropped"])
    r = go(S2, SchedD(k=3, eta=1.0))
    expect("D calls", calls(r), [[0, 1, 2], [0, 1, 2]])
    expect("D status", r["req"]["status"], ["ontime", "ontime", "ontime", "rejected"])
    for nm, sc in (("CoDA-M12", CoDA(m2=True, m3=False)), ("CoDA-M1", CoDA(m2=False, m3=False)),
                   ("F-drop", SchedF(treat="drop", eta=1.0))):
        r = go(S2, sc)
        expect(nm + " calls", calls(r), [[0, 1, 2], [0, 1, 2]])
        expect(nm + " status", r["req"]["status"], ["ontime", "ontime", "ontime", "rejected"])


def t_s3_m3():
    r = go(S3, CoDA(m2=True, m3=True))
    expect("M3 steps", r["req"]["steps"], [7])
    expect("M3 gen", r["req"]["gen"], [1.75])
    expect("M3 ontime", r["req"]["ontime"], [1])
    r = go(S3, CoDA(m2=True, m3=False))
    expect("M12 steps", r["req"]["steps"], [2])
    expect("M12 gen", r["req"]["gen"], [0.5])


def t_ts():
    tr = trace([0, 0], [2, 2], [0.6, 2.4])
    r = go(tr, TS(round_len=1.0, drop="alone"))
    expect("TS calls", calls(r), [[0], [0], [1], [1]])
    expect("TS gen", r["req"]["gen"], [0.5, 1.0])
    expect("TS ontime", r["req"]["ontime"], [1, 1])


def t_horn_vs_flow():
    rng = np.random.default_rng(7)
    bad = 0
    for _ in range(3000):
        n = int(rng.integers(1, 7))
        k = int(rng.integers(1, 4))
        D = [int(x) for x in rng.integers(0, 9, n)]
        rem = [int(x) for x in rng.integers(1, 5, n)]
        h = horn_ok(rem, D, k)
        f, S = flow_assign(rem, D, k)
        if h != f:
            bad += 1
            continue
        if f:  # the slot-1 set of the flow leaves a feasible residual instance
            r2 = [rem[i] - (1 if i in S else 0) for i in range(n)]
            keep = [i for i in range(n) if r2[i] > 0]
            if len(S) > k or not horn_ok([r2[i] for i in keep], [D[i] - 1 for i in keep], k):
                bad += 1
    expect("horn vs flow mismatches", bad, 0)


def t_llf_feasible():
    """LLF executed slot by slot completes every feasible instance (Theorem 1(b))"""
    rng = np.random.default_rng(11)
    bad = 0
    for _ in range(3000):
        n = int(rng.integers(1, 7))
        k = int(rng.integers(1, 4))
        rem = [int(x) for x in rng.integers(1, 5, n)]
        D = [int(rem[i] + rng.integers(0, 5)) for i in range(n)]
        if not horn_ok(rem, D, k):
            continue
        r, t = list(rem), 1
        while any(x > 0 for x in r):
            live = [i for i in range(n) if r[i] > 0]
            live.sort(key=lambda i: (D[i] - t + 1 - r[i], D[i]))
            for i in live[:k]:
                r[i] -= 1
                if r[i] == 0 and t > D[i]:
                    bad += 1
            t += 1
    expect("LLF failures on feasible instances", bad, 0)


def t_safe_sim():
    """safe reserve and forward simulation, hand computed (margin 1): T(r) = 0.125 (1 + r), delta = 0.125, TE(1) = 0.0625;
    three unstarted requests at t = 0, s = 2, d - l = (1, 2, 3), k = 1, tau = 0.25.
    self: floor((dh - 0.0625 - 0.125) / 0.25) = (3, 7, 11); safe: D0 = (4, 8, 12), N = 3, M = 3,
    floor((dh - 0.375 - 0.1875) / 0.25) = (1, 5, 9). Simulation with LLF, one request per call: r0 two calls
    (0.3125 + 0.25) and decode -> 0.6875; r1 -> 1.375; r2 -> 2.0625: feasible; with dh_0 = 0.65 r0 misses."""
    from engine import State
    md = Model(synth={"alpha": 0.125, "beta": 0.125, "dec": 0.125, "te16": 0.0625})
    st = State(md, trace([0, 0, 0], [2, 2, 2], [1.0, 2.0, 3.0]), Q)
    st.Q = [0, 1, 2]
    for j in st.Q:
        st.inq[j] = True
    c = CoDA(dec_reserve="safe", margin=1.0, m3=False)
    c.reset(st)
    base, rem, dh, stv = c._prep(st, st.Q)
    tau = c.Tm[1]
    Ds = c._Dself(dh, stv, tau)
    expect("self D", Ds, [3, 7, 11])
    expect("safe D", c._Dmode([0, 1, 2], rem, dh, stv, tau, Ds), [1, 5, 9])
    c2 = CoDA(dec_reserve="sim", margin=1.0, m3=False)
    c2.reset(st)
    expect("sim feasible", c2._sim(st, [0, 1, 2], 1, rem, dh, stv), True)
    expect("sim infeasible", c2._sim(st, [0, 1, 2], 1, rem, [0.65, 2.0, 3.0], stv), False)
    # k ties to the smaller k: at 0.75 s both k = 1 and k = 2 are feasible in S1, so r1 runs alone
    r = go(S1, CoDA(m2=True, m3=False, ktie="small"))
    expect("ktie small calls", calls(r), [[0], [0], [1], [1], [2], [2]])
    expect("ktie small ontime", r["req"]["ontime"], [1, 1, 1])
    for res in ("safe", "sim", "cum"):  # with no decode and no text encoding all reserves give the S1 sequence
        r = go(S1, CoDA(m2=True, m3=False, dec_reserve=res))
        expect(res + " S1 calls", calls(r), [[0], [0], [1], [1, 2], [2]])


def t_bd_vec():
    """the vectorised T* scoring of BD-roll equals the scalar planner on random states (all 24 option sets)"""
    from engine import State
    rng = np.random.default_rng(5)
    q = Quality(os.path.join(DATA, "quality_s4.json"))
    bad = tot = 0
    for md in (Model(timing=os.path.join(DATA, "timing_v100_s4.json")), M):
        st = State(md, trace([0], [8], [5.0]), q)
        for bm in ("affine", "inverse"):
            for cap in ("deadline", "tstar", "tier"):
                for so in ("tp", "tp_smin"):
                    for ts_ in ("OT", "orig"):
                        b = BDRoll(bmode=bm, cap=cap, sort=so, tsel=ts_)
                        b.reset(st)
                        for _ in range(6):
                            n = int(rng.integers(1, 12))
                            tau = [float(x) for x in rng.uniform(0.0, 12.0, n)]
                            Tc = [int(x) for x in rng.integers(0, 12, n)]
                            sm = [int(x) for x in rng.choice([8, 15, 25], n)]
                            tsl = list(range(1, int(rng.integers(2, 51))))
                            v = b._scores_vec(st, tau, Tc, sm, tsl)
                            s = [b._plan(st, tau, Tc, sm, x)[0] for x in tsl]
                            tot += 1
                            bad += int(v != s)
    expect(f"BD vec vs scalar mismatches over {tot}", bad, 0)
    tr = _rand_trace(4)
    for cap in ("deadline", "tier"):
        r1 = go(tr, BDRoll(cap=cap))
        r2 = go(tr, BDRoll(cap=cap, impl="vec"))
        expect("BD vec run calls " + cap, r2["calls"], r1["calls"])


def t_relax_prefilter():
    """simfix: Horn on slots of length T(1) x margin never rejects a plan that the forward simulation accepts"""
    from engine import State
    md = Model(synth={"alpha": 0.125, "beta": 0.125, "dec": 0.125, "te16": 0.0625})
    st = State(md, trace([0] * 6, [2] * 6, [3.0] * 6), Q)
    c = CoDA(dec_reserve="sim", m3=False)
    c.reset(st)
    rng = np.random.default_rng(9)
    bad = tot = 0
    for _ in range(4000):
        n = int(rng.integers(1, 7))
        k = int(rng.integers(1, 4))
        rem = [int(x) for x in rng.integers(1, 6, n)]
        dh = [float(x) for x in rng.uniform(0.2, 4.0, n)]
        stv = [bool(x) for x in rng.random(n) < 0.5]
        if c._sim(st, list(range(n)), k, rem, dh, stv):
            tot += 1
            bad += int(not horn_ok(rem, c._Drelax(dh, stv), k))
    expect(f"relaxed pre-filter rejections among {tot} feasible plans", bad, 0)


def t_reverify():
    """reverify, hand computed (margin 1): T(r) = 0.125 (1 + r), delta = 0.25, TE = 0; three started requests, rem (3, 2, 2),
    generation deadlines (1.4, 1.8, 2.15) at t = 0. k = 2, prefix {0, 1}: two calls together (0.75), 1 decodes (1.0),
    0 alone (1.25) and decodes at 1.5 > 1.4: the prefix fails. Whole set, k = 2, LLF: {0, 1}, {0, 2}, {0, 1} (1.125),
    decodes 0 at 1.375 <= 1.4 and 1 at 1.625 <= 1.8, then 2 alone (1.875) and decodes at 2.125 <= 2.15: feasible.
    k = 1 needs 7 calls and 3 decodes (2.5 > 2.15); k = 3: 0 decodes at 2.0 > 1.4. Without reverify every k carries a
    violation and the tie goes to k = 3; with reverify k = 2 is violation-free and its first batch is {0, 1}."""
    from engine import State
    md = Model(synth={"alpha": 0.125, "beta": 0.125, "dec": 0.25, "te16": 0.0})
    st = State(md, trace([0, 0, 0], [3, 2, 2], [1.4, 1.8, 2.15]), Q)
    st.Q = [0, 1, 2]
    for j in st.Q:
        st.inq[j] = True
        st.started[j] = True
    c = CoDA(dec_reserve="sim", m3=False, treat="defer", margin=1.0)
    c.reset(st)
    base, rem, dh, stv = c._prep(st, st.Q)
    expect("prefix sim", c._sim(st, [0, 1], 2, rem, dh, stv), False)
    expect("whole sim", c._sim(st, [0, 1, 2], 2, rem, dh, stv), True)
    d1 = c.decide(st)
    expect("reverify k", d1.k, 2)
    expect("reverify batch", d1.batch, [0, 1])
    c0 = CoDA(dec_reserve="sim", m3=False, treat="defer", margin=1.0, reverify=False)
    c0.reset(st)
    d0 = c0.decide(st)
    expect("old k", d0.k, 3)


def t_dec_order():
    """dec_by_d, hand computed (margin 1): T(r) = 0.125 (1 + r), delta = 0.25, TE = 0; two started requests with one step
    left finish in the same k = 2 call (0.375 s). Generation deadlines d - l = (0.65, 0.90), l = (0.30, 0), so d = (0.95,
    0.90). Decoding in d - l order: 0 at 0.625 <= 0.65, 1 at 0.875 <= 0.90 (feasible). The engine decodes in d order:
    1 at 0.625, 0 at 0.875 > 0.65 (0 misses), which the simulation with dec_by_d reproduces."""
    from engine import State
    md = Model(synth={"alpha": 0.125, "beta": 0.125, "dec": 0.25, "te16": 0.0})
    st = State(md, trace([0, 0], [2, 2], [0.95, 0.90]), Q)
    st.tx = [0.30, 0.0]
    st.Q = [0, 1]
    for j in st.Q:
        st.inq[j] = True
        st.started[j] = True
        st.done[j] = 1
    for flag, want in ((False, True), (True, False)):
        c = CoDA(dec_reserve="sim", m3=False, treat="defer", margin=1.0, dec_by_d=flag, tandem=False)
        c.reset(st)
        base, rem, dh, stv = c._prep(st, st.Q)
        expect("rem", rem, [1, 1])
        expect(f"dec_by_d={flag} sim", c._sim(st, [0, 1], 2, rem, dh, stv), want)
    # the engine itself: B batches both (two calls of 0.375 s), then decodes 1 (d = 2.90) before 0 (d = 2.95)
    tr = trace([0, 0], [2, 2], [2.95, 2.90])
    tr["tx"] = np.array([0.30, 0.0])
    r = run(md, tr, SchedB(drop="expired"), dl_mode="edf", qual=Q, seed_key=(9, 9, 9))
    expect("engine decode order (gen)", r["req"]["gen"], [1.25, 1.0])


def t_incumbent():
    """incumbent on the t_reverify instance: with reverify=False every regular candidate carries a violation (k = 3 wins
    the tie); given the last admitted set {0, 1, 2} at k = 2, that candidate simulates feasible and is chosen"""
    from engine import State
    md = Model(synth={"alpha": 0.125, "beta": 0.125, "dec": 0.25, "te16": 0.0})
    st = State(md, trace([0, 0, 0], [3, 2, 2], [1.4, 1.8, 2.15]), Q)
    st.Q = [0, 1, 2]
    for j in st.Q:
        st.inq[j] = True
        st.started[j] = True
    c = CoDA(dec_reserve="sim", m3=False, treat="defer", margin=1.0, reverify=False, tandem=False)
    c.reset(st)
    c._inc = ({0, 1, 2}, 2)
    d = c.decide(st)
    expect("incumbent k", d.k, 2)
    expect("incumbent batch", d.batch, [0, 1])
    expect("incumbent used", (c.inc_cand, c.inc_used), (1, 1))
    c0 = CoDA(dec_reserve="sim", m3=False, treat="defer", margin=1.0, reverify=False, tandem=False, incumbent=False)
    c0.reset(st)
    c0._inc = ({0, 1, 2}, 2)
    expect("incumbent off k", c0.decide(st).k, 3)


def t_tandem():
    """tandem, hand computed. now = 0.25; one image in the shadow downlink (generated at 0, d = 1.0, l = 0.5) has 0.25 s
    left; live requests 0 (d = 1.5, l = 0.25) and 1 (d = 1.75, l = 0.5). Backward in decreasing d: s1 = 1.75 - 0.5 =
    1.25, s0 = min(1.5, 1.25) - 0.25 = 1.0, image: min(1.0, 1.0) - 0.25 = 0.75. dh = d_hat - now = (0.75, 1.0); without
    the tandem rule d - l - now = (1.0, 1.0). Then the shadow's generation times must equal the engine's log."""
    from engine import State
    md = Model(synth={"alpha": 0.125, "beta": 0.125, "dec": 0.125, "te16": 0.0625})
    st = State(md, trace([0, 0, 0], [2, 2, 2], [1.5, 1.75, 1.0]), Q)
    st.tx = [0.25, 0.5, 0.5]
    st.now = 0.25
    st.Q = [0, 1]
    for j in st.Q:
        st.inq[j] = True
    for flag, want in ((True, [0.75, 1.0]), (False, [1.0, 1.0])):
        c = CoDA(dec_reserve="sim", m3=False, treat="defer", tandem=flag)
        c.reset(st)
        c._shadow = [[0.0, 1.0, 0.5, 2]]
        base, rem, dh, stv = c._prep(st, st.Q)
        expect(f"tandem={flag} dh", dh, want)
    c = CoDA(dec_reserve="sim", m3=False, treat="defer")
    c.reset(st)
    c._shadow = [[0.0, 1.0, 0.5, 2]]
    c._prep(st, st.Q)
    expect("shadow advanced", c._shadow, [[0.25, 1.0, 0.25, 2]])
    seen = {}

    class Rec(CoDA):
        def _shadow_push(self, st_, dc):
            n0 = len(self._shadow)
            super()._shadow_push(st_, dc)
            for g, d, w, j in self._shadow[n0:]:
                seen[j] = g

    tr = _rand_trace(7, n=12, H=4.0)
    r = run(md, tr, Rec(dec_reserve="sim", treat="defer"), dl_mode="edf", qual=Q, seed_key=(9, 9, 9))
    gen = {j: g for j, g in enumerate(r["req"]["gen"]) if g is not None}
    expect("shadow generation times", seen, gen)


def t_fix_start():
    """fix_start, hand computed: request 0 started (s_min = 2, 3 steps done, target 7), request 1 not started. With
    fix_start the base target of 0 stays 7 (4 steps left), M3 adds nothing to it and the decision keeps its target at 7.
    Without it the base target is done + 1 = 4. Then on a random trace the default CoDA ends every generated request at
    its start target (startrec), and the recorder does not change the call log."""
    from engine import State
    from startrec import StartRec
    st = State(M, trace([0, 0], [2, 2], [9.0, 10.0]), Q)
    st.Q = [0, 1]
    for j in st.Q:
        st.inq[j] = True
    st.started[0], st.done[0], st.tgt[0] = True, 3, 7
    c = CoDA(dec_reserve="sim", treat="defer", m3=True)
    c.reset(st)
    base, rem, dh, stv = c._prep(st, st.Q)
    expect("fixed base", (base[0], rem[0]), (7, 4))
    expect("fixed target", c.decide(st).targets[0], 7)
    c0 = CoDA(dec_reserve="sim", treat="defer", m3=True, fix_start=False, incumbent=False, tandem=False)
    c0.reset(st)
    expect("old base", c0._prep(st, st.Q)[0][0], 4)
    md = Model(synth={"alpha": 0.125, "beta": 0.125, "dec": 0.125, "te16": 0.0625})
    tr = _rand_trace(8, n=20, H=6.0)
    rec = StartRec(CoDA(dec_reserve="sim", treat="defer", m3=True))
    r1 = run(md, tr, rec, dl_mode="edf", qual=Q, seed_key=(9, 9, 9))
    r0 = run(md, tr, CoDA(dec_reserve="sim", treat="defer", m3=True), dl_mode="edf", qual=Q, seed_key=(9, 9, 9))
    expect("recorder leaves the calls", r1["calls"], r0["calls"])
    bad = [j for j, g in enumerate(r1["req"]["gen"]) if g is not None and r1["req"]["steps"][j] != rec.tgt_start[j]]
    expect("steps equal start targets", bad, [])


def t_virtual():
    """m3res, hand computed (synthetic GPU T(1) = 0.25 s, no decode or text encoding, margin 1, k = 1). now = 30 s,
    arrivals at 1, ..., 30 s (lam_hat = 1); request 0 (arrived at 0, s_min = 2, d - l - now = 2.0 s) is alone in A.
    v-ph: H = 2, two virtual requests at 1.0 and 2.0 s copying requests 30 and 29 (relative deadline 0.75 s): slot
    deadlines 8 (real), 7 and 11 (virtual); Horn at t = 7 gives 2 + (r - 1) <= 7, so r <= 6 and 4 steps are added; the
    simulation with releases (real 4 calls, virtual 1 at 1.0 s, LLF) ends everything on time. rho rule: rho = 1 x 2 x
    0.25 / 1 = 0.5, slot 0.5 s, slot deadline 4, 2 steps added."""
    from engine import State
    n = 31
    a = [0.0] + [float(i) for i in range(1, n)]
    d = [32.0] + [x + 0.75 for x in a[1:]]
    st = State(M, trace(a, [2] * n, d), Q)
    st.now = 30.0
    st.arr_t, st.arr_s = list(a), [2] * n
    st.Q = [0]
    st.inq[0] = True
    for res, want in (("rho", [2]), ("ph", [4]), ("phnw", [4])):
        c = CoDA(dec_reserve="sim", treat="defer", margin=1.0, m3=True, m3res=res)
        c.reset(st)
        base, rem, dh, stv = c._prep(st, st.Q)
        expect(f"dh {res}", dh, [2.0])
        if res != "rho":
            expect("virtual", [(v[0], v[1], v[2]) for v in c._virtual(st, [0], dh)], [(1.75, 2, 1.0), (2.75, 2, 2.0)])
        expect(f"M3 {res}", c._m3(st, st.Q, [0], 1, 1, rem, dh, stv), want)


def t_cap_rule():
    """capacity rule: last crossing. rates 0.3, 0.5, 0.7, 0.9 with on-time 0.94, 0.97, 0.96, 0.90: first crossing < 0.3, last
    crossing 0.7 + 0.2 (0.96 - 0.95) / (0.96 - 0.90) = 0.7333...; metrics and recheck agree"""
    import metrics
    import recheck
    L, g = [0.3, 0.5, 0.7, 0.9], [0.94, 0.97, 0.96, 0.90]
    c = metrics.capacity(L, g)
    expect("last flag", c["flag"], "=")
    assert abs(c["cap"] - (0.7 + 0.2 * 0.01 / 0.06)) < 1e-12, c
    expect("first", metrics.capacity(L, g, rule="first"), {"cap": 0.3, "flag": "<"})
    r = recheck.cap_interp(L, g)
    assert abs(r[0] - c["cap"]) < 1e-12 and r[1] == "=", r
    expect("all above", metrics.capacity(L, [0.99] * 4), {"cap": 0.9, "flag": ">="})
    expect("none above", metrics.capacity(L, [0.9] * 4), {"cap": 0.3, "flag": "<"})


def t_default_m3():
    """CoDA defaults to M1 + M2 (M3 off); the registry entry CoDA builds that version, CoDA+M3rho the old one"""
    import run as R
    expect("default m3", CoDA().m3, False)
    c = R.REG["CoDA"][0](**R.REG["CoDA"][1][0])
    expect("registry CoDA", (c.m3, c.m2, c.dec_reserve, c.treat, c.rule, c.incumbent, c.tandem, c.fix_start),
           (False, True, "sim", "defer", "llf", True, True, True))
    expect("registry CoDA+M3rho", R.REG["CoDA+M3rho"][0](**R.REG["CoDA+M3rho"][1][0]).m3, True)


def t_theta():
    """tier weighting: unstarted requests have rem = s_min, so theta = 0.5 and 1 order removals like theta = 0"""
    tr = _rand_trace(6)
    r0 = go(tr, CoDA())
    for th in (0.5, 1.0):
        r = go(tr, CoDA(theta=th))
        expect(f"theta {th} calls", r["calls"], r0["calls"])
        expect(f"theta {th} status", r["req"]["status"], r0["req"]["status"])


def t_bdroll():
    """one request, cap deadline: steps until the budget is below T(1) (8 steps of 0.25 s within 2.1 s)"""
    tr = trace([0], [2], [2.1])
    for nm, sc in (("event", BDRoll()), ("call", BDRoll(replan="call")), ("affine", BDRoll(bmode="affine"))):
        r = go(tr, sc)
        expect(nm + " steps", r["req"]["steps"], [8])
        expect(nm + " gen", r["req"]["gen"], [2.0])
        expect(nm + " ontime", r["req"]["ontime"], [1])
    r = go(tr, BDRoll(cap="tier"))
    expect("tier steps", r["req"]["steps"], [2])


def t_et():
    r = go(S1, EdgeT2I(mode="event", order="fcfs", drop="none", rho=None))
    expect("ET event calls", calls(r), [[0], [0], [1], [1], [2], [2]])
    expect("ET event gen", r["req"]["gen"], [0.5, 1.0, 1.5])
    # quality stage, hand computed: rho_avg = 0.777451, Y(14) = 0.04662, Y(15) = 0.03867, Y(16) = 0.04156 -> n = 15
    r = go(trace([0], [8], [10.0]), EdgeT2I(mode="event", V=0.01, rho=0.5, nmax=50))
    expect("ET quality steps", r["req"]["steps"], [15])
    expect("ET quality gen", r["req"]["gen"], [3.75])
    # slot mode: arrival at 0.1 waits for the boundary 0.5
    r = go(trace([0.1], [2], [2.0]), EdgeT2I(mode=0.5, rho=None))
    expect("ET slot call times", r["calls"]["t"], [0.5, 0.75])
    expect("ET slot gen", r["req"]["gen"], [1.0])


def t_gao():
    m = Model(timing=os.path.join(DATA, "timing_v100_s4.json"))
    q = Quality(os.path.join(DATA, "quality_s4.json"))
    for scn in ("T1", "T2"):
        sc = scenario(scn)
        zl, il = solve(m, q.tab["clip"], 1.0, sc, 0.3, 652000.0, "orig", 0.7, 0.01, seed=1)
        zh, ih = solve(m, q.tab["clip"], 1.0, sc, 0.3, 652000.0, "orig", 0.7, 3.0, seed=1)
        zo, io = solve(m, q.tab["clip"], 1.0, sc, 0.3, 652000.0, "OT", seed=1)
        assert all(z == f["smin"] for z, f in zip(zh, ih["flows"])), (scn, zh)
        assert il["mean_steps"] > ih["mean_steps"], (scn, il["mean_steps"], ih["mean_steps"])
        for info in (il, ih, io):
            assert info["gap"] >= -1e-9 and info["used"] in ("mcts", "exhaustive")
        print(f"    GAO {scn}: w2=0.01 z={zl} gap={il['gap']:.2e} ({il['used']}); w2=3 z={zh}; OT z={zo} gap={io['gap']:.2e}"
              f" ({io['used']}); combos {il['combos']}")


def _rand_trace(seed, n=40, H=20.0):
    rng = np.random.default_rng(seed)
    a = np.sort(rng.uniform(0, H, n))
    s = rng.choice([2, 3, 5], n)
    d = a + rng.uniform(1.0, 4.0, n)
    return {"a": a, "d": d, "s": s, "tx": rng.uniform(0, 0.02, n), "inter": rng.random(n) < 0.4,
            "L": np.zeros(n), "eta": np.ones(n)}


def t_invariants():
    tr = _rand_trace(3)
    scheds = [SchedA(), SchedB(), SchedC(k=3), SchedD(k=3), SchedE(), SchedF(treat="drop"), SchedF(treat="defer"),
              CoDA(m2=False, m3=False), CoDA(), CoDA(treat="defer"), CoDA(m3=False, rule="flow"),
              CoDA(m3=False, rule="edf_lrw"), CoDA(dec_reserve="cum"), CoDA(dec_reserve="safe"), CoDA(dec_reserve="sim", treat="defer", ktie="small"), CoDA(m2=False, dec_reserve="sim"), CoDA(dec_reserve="sim", rule="edf_lrw"), BDRoll(), BDRoll(bmode="affine", cap="tier", sort="tp_smin", drop="alone", tgrid="coarse"), BDRoll(cap="tstar", replan="call", tsel="orig"), EdgeT2I(), EdgeT2I(mode=0.5, order="edf", drop="alone", rho=0.5), EdgeT2I(mode="event", drop="expired", rho=0.25, V=0.01), GaoS(ctx={"lam": 2.0, "scen": scenario("T1"), "cbar": 1e5}, Km=200), GaoS(reward="OT", order="edf", drop="alone", ctx={"lam": 2.0, "scen": scenario("T2"), "cbar": 1e5}, Km=200),
              TS(round_len=0.5), TS(round_len=0.25, drop="expired")]
    for sc in scheds:
        for dl in ("edf", "np_edf", "ps"):
            r = go(tr, sc, dl)
            rq, cs = r["req"], calls(r)
            cnt = [0] * len(rq["a"])
            for c in cs:
                assert len(c) <= 32 and len(set(c)) == len(c)
                for j in c:
                    cnt[j] += 1
            assert cnt == rq["steps"], (sc.name, "steps")
            for j in range(len(rq["a"])):
                if rq["ontime"][j]:
                    assert rq["steps"][j] >= rq["smin"][j] and rq["dl_end"][j] <= rq["d"][j] + 1e-9
                assert rq["status"][j] in ("ontime", "late", "rejected", "removed", "dropped"), rq["status"][j]
            ts = r["calls"]["t"]
            assert all(ts[i + 1] >= ts[i] + r["calls"]["dur"][i] - 1e-12 for i in range(len(ts) - 1))


def t_rl_env():
    from rl_env import StepBatchEnv
    env = StepBatchEnv(M, _rand_trace(5), qual=Q)
    o = env.reset()
    assert o.shape == (env.obs_dim,)
    rng = np.random.default_rng(0)
    done, tot, steps = False, 0.0, 0
    while not done:
        o, rwd, done, info = env.step((int(rng.integers(0, 10)), int(rng.integers(0, 2))))
        tot += rwd
        steps += 1
    assert "summary" in info and steps > 0
    print(f"    rl_env: {steps} steps, reward {tot}, goodput {info['summary']['goodput']:.3f}")


def t_real_model():
    m = Model(timing=os.path.join(DATA, "timing_v100_s4.json"))
    q = Quality(os.path.join(DATA, "quality_s4.json"))
    for r, want in ((1, 0.0507), (2, 0.0837), (4, 0.1463), (8, 0.2784), (32, 1.064)):
        assert abs(m.T(r) - want) < 6e-4, (r, m.T(r))
    assert abs(m.t_dec1 - 0.0627) < 1e-3 and abs(m.TE(8) - 0.0170) < 1e-3
    for mt in ("clip", "cos"):
        t = q.tab[mt]
        assert np.all(np.diff(t[2:]) >= -1e-12), mt
        assert np.all(np.diff(t[2:], 2) <= 1e-12), mt
    print(f"    V100: T(1)={m.T(1)*1e3:.1f} T(2)={m.T(2)*1e3:.1f} T(32)={m.T(32)*1e3:.1f} ms, dec={m.t_dec1*1e3:.1f} ms, "
          f"chord alpha={m.alpha_chord*1e3:.1f} beta={m.beta_chord*1e3:.1f} ms")
    print("    q_clip(8,15,25,50)=" + ",".join(f"{q.tab['clip'][s]:.3f}" for s in (8, 15, 25, 50)) +
          "  q_cos(8,15,25,30,50)=" + ",".join(f"{q.tab['cos'][s]:.3f}" for s in (8, 15, 25, 30, 50)))


TESTS = [t_s1_A, t_s1_B, t_s1_C2, t_s1_coda, t_s2, t_s3_m3, t_ts, t_safe_sim, t_relax_prefilter, t_reverify, t_dec_order, t_incumbent, t_tandem, t_fix_start, t_virtual, t_cap_rule, t_default_m3, t_bd_vec, t_theta, t_bdroll, t_et, t_gao, t_horn_vs_flow, t_llf_feasible,
         t_invariants, t_rl_env, t_real_model]

if __name__ == "__main__":
    nf = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            nf += 1
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}")
    print(f"UNIT TESTS: {len(TESTS) - nf} passed, {nf} failed")
    sys.exit(1 if nf else 0)
