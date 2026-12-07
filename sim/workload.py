# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Request traces of the simulator.

A trace is fully determined by (scenario, arrival rate, seed): rng = default_rng([seed, round(1000*lam), sid]). For
the scenarios T1 and T2 the draw order is the one of make_trace in the first rough-estimate script, so the traces of the rough
estimate are reproduced exactly (checked by the regression step). Every scheme sees the same trace.

Scenario keys: H (s), sid, smin (tiers), psmin, deadline {"type": "uniform", lo, hi} or
{"type": "mix", p_inter, inter: [lo, hi], normal: [lo, hi]}, bw (Hz), eta [lo, hi] (bit/s/Hz),
arrival {"type": "poisson"} or {"type": "mmpp", ratio, t_hi, t_lo} (two-state MMPP with the same mean rate).
Image sizes are drawn with replacement from the measured JPEG sizes of the 1800 generated images.
"""
import json

import numpy as np

BASE = {"H": 300.0, "smin": [8, 15, 25], "psmin": [0.3, 0.4, 0.3], "bw": 20e6, "eta": [1.0, 6.0],
        "arrival": {"type": "poisson"}}
SCEN = {
    "T1": {"sid": 1, "deadline": {"type": "uniform", "lo": 3.0, "hi": 10.0}},
    "T2": {"sid": 2, "deadline": {"type": "mix", "p_inter": 0.4, "inter": [1.5, 3.0], "normal": [5.0, 15.0]}},
}


def load_bits(path):
    """image sizes in bits, in the sorted-path order of the generated images (same order as the rough estimate)"""
    with open(path) as f:
        j = json.load(f)
    return np.array(j["bytes"], float) * 8.0


def scenario(name, over=None):
    """name: T1, T2, or a custom name with over = {"base": "T2", "sid": ..., ...}"""
    over = dict(over or {})
    base = over.pop("base", name)
    sc = json.loads(json.dumps(BASE))
    sc.update(json.loads(json.dumps(SCEN.get(base, {}))))
    sc.update(over)
    sc["name"] = name
    if "sid" not in sc:
        raise ValueError(f"scenario {name} needs a sid")
    return sc


def _arrivals(rng, lam, H, arr):
    if arr["type"] == "poisson":
        n = int(rng.poisson(lam * H))
        return np.sort(rng.uniform(0, H, n))
    if arr["type"] == "mmpp":
        ratio, th, tl = float(arr.get("ratio", 4.0)), float(arr.get("t_hi", 10.0)), float(arr.get("t_lo", 30.0))
        pi = th / (th + tl)
        lam_lo = lam / (pi * ratio + 1.0 - pi)
        lam_hi = ratio * lam_lo
        t, hi, out = 0.0, bool(rng.random() < pi), []
        while t < H:
            end = min(H, t + rng.exponential(th if hi else tl))
            k = int(rng.poisson((lam_hi if hi else lam_lo) * (end - t)))
            out.append(rng.uniform(t, end, k))
            t, hi = end, not hi
        return np.sort(np.concatenate(out)) if out else np.zeros(0)
    raise ValueError(arr["type"])


def make_trace(sc, lam, seed, bits):
    rng = np.random.default_rng([int(seed), int(round(lam * 1000)), int(sc["sid"])])
    H = float(sc["H"])
    a = _arrivals(rng, lam, H, sc["arrival"])
    n = len(a)
    s = rng.choice(np.array(sc["smin"]), size=n, p=np.array(sc["psmin"], float))
    dl = sc["deadline"]
    if dl["type"] == "uniform":
        D = rng.uniform(dl["lo"], dl["hi"], n)
        inter = np.zeros(n, bool)
    elif dl["type"] == "mix":
        inter = rng.random(n) < dl["p_inter"]
        D = np.where(inter, rng.uniform(dl["inter"][0], dl["inter"][1], n), rng.uniform(dl["normal"][0], dl["normal"][1], n))
    else:
        raise ValueError(dl["type"])
    L = rng.choice(bits, size=n, replace=True)
    eta = rng.uniform(sc["eta"][0], sc["eta"][1], n)
    return {"a": a, "d": a + D, "s": s, "tx": L / (sc["bw"] * eta), "inter": inter, "L": L, "eta": eta}
