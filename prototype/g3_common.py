# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Shared helpers of the GPU prototype.

The simulator is imported read-only from ../sim. Nothing in it is modified; the prototype only builds traces,
schedulers and engine.State objects from it.

Trace: the simulator draws a 300 s trace (workload.make_trace, rng = default_rng([seed, round(1000 lam), sid])); the prototype
keeps its prefix, the requests with arrival time < hcut (200 s for the main runs). The simulator replay uses the same
truncated trace.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# simulator directory (default ../sim); G3_SIM may point to another copy
SIM = os.path.join(HERE, os.environ.get("G3_SIM", os.path.join("..", "sim")))
if SIM not in sys.path:
    sys.path.insert(0, SIM)

from model import Model, Quality  # noqa: E402
from policies.bdroll import BDRoll  # noqa: E402
from policies.coda import CoDA  # noqa: E402
from policies.rules import SchedA, SchedB, SchedD  # noqa: E402
from workload import load_bits, make_trace, scenario  # noqa: E402

TIMING = os.path.join(SIM, "..", "data", "timing_v100_s4.json")
QUALITY = os.path.join(SIM, "..", "data", "quality_s4.json")
JPEG = os.path.join(SIM, "..", "data", "jpeg_bits_s2.json")
CHOSEN = os.path.join(HERE, "selected_coda.json")  # CoDA configuration of the full runs (the final CoDA uses R2_PARAM)
H_SIM = 300.0
DL_MODE = "edf"
CLASSES = {"CoDA": CoDA, "BD-roll-full": BDRoll, "D": SchedD, "A": SchedA, "B": SchedB}
POINTS = [("T1", 1.3), ("T1", 1.5), ("T2", 1.1), ("T2", 1.3)]
METHODS = ["CoDA", "BD-roll-full", "D", "A", "B"]
TUNED = ("D", "B", "BD-roll-full")       # tuned on the validation seeds with the simulator
VAL_SEEDS = (100, 101, 102)
EVAL_SEED = 0
HCUT = 200.0
# smoke: the CoDA run plus 10 s adapter checks of the other code paths (parameters fixed here, not tuned)
SMOKE_CHECKS = [
    ("BD-roll-full", {"bmode": "inverse", "cap": "tier", "sort": "tp", "drop": "alone", "tsel": "orig", "tgrid": "full"},
     "tier"),
    ("BD-roll-full", {"bmode": "inverse", "cap": "deadline", "sort": "tp", "drop": "orig", "tsel": "OT", "tgrid": "full"},
     "deadline"),
    ("D", {"k": 4, "eta": 1.15}, ""),
    ("A", {}, ""),
    ("B", {"drop": "alone"}, ""),
]


# mode r2: the final CoDA of the paper (admission and batching, protected commitments, incumbent candidate, backward
# pass for the generation deadlines, no step augmentation, step counts fixed at the start), every option explicit
R2_PARAM = {"m2": True, "m3": False, "treat": "defer", "rule": "llf", "dec_reserve": "sim", "ktie": "large",
            "simfix": True, "commit_first": True, "reverify": True, "dec_by_d": True, "incumbent": True, "tandem": True,
            "fix_start": True}


def load_model():
    return Model(timing=TIMING), Quality(QUALITY), load_bits(JPEG)


def trace(scen, lam, seed, hcut, bits):
    """prefix (a < hcut) of the simulator's 300 s trace; returns (trace, scenario, seed_key as in run.py)"""
    sc = scenario(scen, {"H": H_SIM})
    tr = make_trace(sc, lam, seed, bits)
    n = len(tr["a"])
    msk = np.asarray(tr["a"]) < hcut
    out = {}
    for k, v in tr.items():
        v = np.asarray(v)
        out[k] = v[msk] if v.ndim == 1 and len(v) == n else v
    return out, sc, (sc["sid"], round(lam * 1000), seed)


def make_sched(method, param):
    return CLASSES[method](**param)


def run_id(r):
    suf = ("__" + r["suffix"]) if r.get("suffix") else ""
    return f"{r['scen']}_lam{r['lam']:.3f}_s{r['seed']}_h{int(r['hcut'])}_{r['method']}{suf}"


def chosen_coda():
    with open(CHOSEN) as f:
        return json.load(f)["param"]


def build_plan(mode, tune_path=None):
    """list of runs; every run is served on the GPU and replayed in the simulator with the same parameters"""
    coda = chosen_coda()
    runs = []
    if mode == "r2":  # only CoDA on the four points of the full runs; the other methods are reused from the full runs
        for scen, lam in POINTS:
            runs.append({"scen": scen, "lam": lam, "seed": EVAL_SEED, "hcut": HCUT, "method": "CoDA",
                         "param": dict(R2_PARAM), "tag": "main", "suffix": "r2"})
    elif mode == "smoke":
        runs.append({"scen": "T1", "lam": 1.5, "seed": EVAL_SEED, "hcut": 30.0, "method": "CoDA", "param": coda,
                     "tag": "smoke"})
        for m, prm, suf in SMOKE_CHECKS:
            runs.append({"scen": "T1", "lam": 1.5, "seed": EVAL_SEED, "hcut": 10.0, "method": m, "param": prm,
                         "tag": "check", "suffix": suf})
    else:
        with open(tune_path) as f:
            tuned = json.load(f)["chosen"]
        for scen, lam in POINTS:
            for m in METHODS:
                if m == "CoDA":
                    prm = coda
                elif m == "A":
                    prm = {}
                else:
                    prm = tuned[f"{scen}_{lam:.3f}"][m]["param"]
                runs.append({"scen": scen, "lam": lam, "seed": EVAL_SEED, "hcut": HCUT, "method": m, "param": prm,
                             "tag": "main"})
    for r in runs:
        r["id"] = run_id(r)
    return runs
