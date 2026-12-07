# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Add the start-step record (startrec.py) to stored runs by replaying them.

python augment_start.py --src SRC_OUT --dst DST_OUT --schemes A,B,BD-roll-full,... [--settings SETTINGS_JSON]
                        [--set fix_start=false,...] [--fill D2SAC,PPO] [--procs N]
For every SRC_OUT/runs/<scen>/<scheme>/lam*_s*.json.gz of the listed schemes the trace is rebuilt (P1 scenarios with the
default model, sweep2 settings from SETTINGS_JSON), the scheme runs with the stored parameter set (CoDA*: plus the --set
overrides) wrapped in startrec.StartRec, and only if the per-call and per-request logs are identical to the stored ones
the run is written to DST_OUT at the same path with req.tgt_start, the summary fields of startrec.start_metrics and
meta.qtab. --fill schemes (external DRL policies, which never set targets) get tgt_start = final target of every started
request, marked in meta.tgt_start_from. The source files are not changed. Report: DST_OUT/augment_<tag>.json.
"""
import argparse
import glob
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run as R  # noqa: E402
import sweep2 as S2  # noqa: E402
from engine import run as run_engine  # noqa: E402
from model import Model  # noqa: E402
from startrec import StartRec, start_metrics  # noqa: E402
from workload import make_trace, scenario  # noqa: E402

KEYS_REQ = ("steps", "tgt", "start", "gen", "dl_end", "status", "ontime")
KEYS_CALL = ("t", "nb", "dur", "k", "mem")
CFG = {"timing": "../data/timing_v100_s4.json", "quality": "../data/quality_s4.json", "jpeg": "../data/jpeg_bits_s2.json",
       "dl_mode": "edf", "H": 300.0}
X = {}


def winit(sets, over):
    R.init(CFG)
    X["sets"] = {s["name"]: s for s in sets}
    X["over"] = over
    X["m"] = {}


def _ctx(scen):
    """model, image sizes and scenario of a P1 scenario or a sweep2 setting"""
    s = X["sets"].get(scen)
    if s is None:
        return R.G["m"], R.G["bits"], R.scen_of(R.G["cfg"], scen)
    k = (s["timing"], json.dumps(s["synth"], sort_keys=True) if s["synth"] else None)
    if k not in X["m"]:
        X["m"][k] = Model(timing=S2._p(s["timing"]), synth=s["synth"])
    return X["m"][k], R.G["bits"] * float(s["jpeg_scale"]), scenario(scen, dict(s["scen"], H=S2.H))


def one(args):
    f, src, dst, fill = args
    t0 = time.time()
    with gzip.open(f, "rt") as fh:
        doc = json.load(fh)
    m = doc["meta"]
    scheme, scen, lam, seed = m["scheme"], m["scen"], float(m["lam"]), int(m["seed"])
    rel = os.path.relpath(f, src)
    out = os.path.join(dst, rel)
    if scheme in fill:
        rq = doc["req"]
        rq["tgt_start"] = [rq["tgt"][j] if rq["start"][j] is not None else None for j in range(len(rq["steps"]))]
        m["tgt_start_from"] = "final target (external policy, targets never set)"
        mism = []
    else:
        model, bits, sc = _ctx(scen)
        if scheme == "BD-roll-4":
            cls = S2.BDRoll
        else:
            cls = R.REG[scheme][0]
        prm = dict(m["param"])
        if scheme.startswith("CoDA") and X["over"]:
            prm.update(X["over"])
        kw = dict(prm, ctx={"lam": lam, "scen": sc, "cbar": float(bits.mean())}) if getattr(cls, "needs_ctx", False) else prm
        tr = make_trace(sc, lam, seed, bits)
        rec = StartRec(cls(**kw))
        res = run_engine(model, tr, rec, dl_mode=m.get("dl_mode", "edf"), qual=R.G["q"],
                         seed_key=(sc["sid"], round(lam * 1000), seed), keep_log=True)
        mism = [("calls." + k) for k in KEYS_CALL if res["calls"][k] != doc["calls"][k]]
        mism += [("req." + k) for k in KEYS_REQ if res["req"][k] != doc["req"][k]]
        if not mism:
            doc["req"]["tgt_start"] = rec.tgt_start
            m["tgt_start_from"] = "replay with startrec"
            if X["over"] and scheme.startswith("CoDA"):
                m["replay_set"] = X["over"]
    if not mism:
        m["qtab"] = R.G["qtab"]
        doc["summary"].update(start_metrics(doc["req"], R.G["qtab"]))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with gzip.open(out + ".tmp", "wt") as fh:
            json.dump(doc, fh, default=float)
        os.replace(out + ".tmp", out)
    s = doc["summary"]
    return {"file": rel, "scheme": scheme, "scen": scen, "mismatch": mism, "n_inc_ontime": s.get("n_inc_ontime"),
            "n_dec_ontime": s.get("n_dec_ontime"), "n_ontime": s.get("n_ontime"), "wall_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--schemes", required=True)
    ap.add_argument("--settings", default="")
    ap.add_argument("--set", default="")
    ap.add_argument("--fill", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--tag", default="")
    A = ap.parse_args()
    sets = json.load(open(A.settings)) if A.settings else []
    over = {}
    for part in [x for x in A.set.split(",") if x]:
        k, v = part.split("=", 1)
        if v.lower() in ("true", "false"):
            over[k] = v.lower() == "true"
        else:
            try:
                over[k] = float(v) if "." in v else int(v)
            except ValueError:  # string options
                over[k] = v
    fill = set(x for x in A.fill.split(",") if x)
    os.makedirs(A.dst, exist_ok=True)
    files = []
    for sch in A.schemes.split(","):
        files += [(f, A.src, A.dst, fill) for f in sorted(glob.glob(os.path.join(A.src, "runs", "*", sch, "*.json.gz")))]
    files.sort(key=lambda x: "BD-roll" not in x[0])
    t0 = time.time()
    with Pool(A.procs, initializer=winit, initargs=(sets, over)) as pool:
        res = list(pool.imap_unordered(one, files))
    by = {}
    for r in res:
        b = by.setdefault((r["scen"].split("_")[0] if "_" in r["scen"] else r["scen"], r["scheme"]),
                          [0, 0, 0, 0, 0])
        b[0] += 1
        b[1] += int(bool(r["mismatch"]))
        b[2] += r["n_inc_ontime"] or 0
        b[3] += r["n_dec_ontime"] or 0
        b[4] += r["n_ontime"] or 0
    for (g, sch), b in sorted(by.items()):
        print(f"AUGMENT {g} {sch}: runs {b[0]}, mismatching {b[1]}, on-time {b[4]}, raised after start {b[2]}, "
              f"lowered after start {b[3]}")
    nm = sum(1 for r in res if r["mismatch"])
    print(f"AUGMENT TOTAL runs {len(res)} mismatching {nm} wall {time.time() - t0:.0f}s")
    json.dump({"runs": len(res), "mismatching": nm, "results": res}, open(os.path.join(A.dst, f"augment{A.tag}.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
