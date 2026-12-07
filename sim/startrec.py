# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Start-step recorder and the quality accounting of requests whose step count changes after they start.

StartRec(sched) wraps a scheduler without changing any decision. When a decision with a batch is returned, every member
that has not started yet makes its first step in this call; its target step count at that moment follows the engine's
rule (a target t given in the decision becomes max(t, done + 1), otherwise the current target). The list is written to
the run's req.tgt_start (None for requests that never started).

start_metrics(req, qual) gives, per run: on-time requests whose step count was raised (steps > tgt_start) or lowered
(steps < tgt_start) after they started, the on-time rate when lowered requests do not count as meeting their tier
(goodput_fix), and the mean fidelity of the counted on-time requests with raised requests valued at their start step
count (q_<metric>_ontime_fix), as measured on the GPU prototype (raised requests reach only the quality of
their start step count, lowered ones fall below their tier).
"""


class StartRec:
    def __init__(self, inner):
        self._inner = inner
        self.tgt_start = None

    def __getattr__(self, k):  # name, order, dl_mode, external, on_tick, on_arrival, stats, ...
        return getattr(self._inner, k)

    def reset(self, st):
        self.tgt_start = [None] * st.n
        return self._inner.reset(st)

    def decide(self, st):
        dc = self._inner.decide(st)
        if dc is not None and dc.batch:
            tg = dc.targets or {}
            for j in dc.batch:
                if not st.started[j] and self.tgt_start[j] is None:
                    self.tgt_start[j] = max(int(tg[j]), st.done[j] + 1) if j in tg else st.tgt[j]
        return dc


def qtab_of(qual):
    return {"smax": int(qual.smax), **{mt: [float(x) for x in tab] for mt, tab in qual.tab.items()}}


def start_metrics(req, qtab):
    n = len(req["steps"])
    ts = req.get("tgt_start")
    on = [bool(x) for x in req["ontime"]]
    n_on = sum(on)
    inc = dec = 0
    keep = []
    for j in range(n):
        if not on[j]:
            continue
        t0 = ts[j] if ts is not None else None
        s = req["steps"][j]
        if t0 is not None and s > t0:
            inc += 1
        if t0 is not None and s < t0:
            dec += 1
            continue
        keep.append(min(s, t0) if t0 is not None else s)
    out = {"n_ontime": n_on, "n_inc_ontime": inc, "n_dec_ontime": dec, "frac_inc_ontime": inc / max(n_on, 1),
           "frac_dec_ontime": dec / max(n_on, 1), "goodput_fix": len(keep) / n if n else 1.0}
    sm = qtab["smax"]
    for mt in ("cos", "clip"):
        if mt in qtab:
            tab = qtab[mt]
            out[f"q_{mt}_ontime_fix"] = sum(tab[min(s, sm)] for s in keep) / len(keep) if keep else None
    return out
