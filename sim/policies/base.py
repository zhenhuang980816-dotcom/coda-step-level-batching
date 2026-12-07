# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Scheduler base class and shared helpers."""
from engine import Decision  # noqa: F401  (re-exported for the policies)

BMAX = 32


class Base:
    name = "base"
    order = "deadline"  # queue order kept by the engine: "deadline" or "arrival"
    dl_mode = None      # None: the run's downlink mode
    external = False

    def reset(self, st):
        pass

    def on_tick(self, st):
        return None

    def on_arrival(self, st, i):
        return None

    def decide(self, st):
        raise NotImplementedError

    def stats(self):
        return {}


def alone_ok(st, j):
    """request j can still finish its current target if served alone from now (same expression as the rough estimate)"""
    return st.now + (st.tgt[j] - st.done[j]) * st.T1 + st.dec + (0.0 if st.started[j] else st.te1) + st.tx[j] <= st.d[j] + 1e-9


def alone_ok_rem(st, j, rem):
    return st.now + rem * st.T1 + st.dec + (0.0 if st.started[j] else st.te1) + st.tx[j] <= st.d[j] + 1e-9
