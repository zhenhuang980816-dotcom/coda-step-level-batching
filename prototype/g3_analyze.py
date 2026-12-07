# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""G3 analysis: real runs against the simulator on the same truncated traces.

python g3_analyze.py --out OUT [--tags main]
Reads OUT/real/*.json.gz (served on the GPU), OUT/sim/*.json.gz (simulator replay), OUT/post.json and OUT/calib_*.json.
Per run: on-time rate real and simulated (difference in percentage points and in %), agreement of the per-request
on-time flags, started-but-late (commitment violation) counts, mean batch, calls, decision time as a share of the wall
clock (sum of decide and on_arrival times / run length), other loop overhead, GPU busy share.
Per call (runs with the selected tags): measured call time against the model of the simulator: UNet part (wall time of
the step, CUDA-synchronised) against T(r), the GPU time of the UNet forward (CUDA events) against T(r), the whole call
(text encoding + step) against T(r) + TE(new starts); grouped by r: count, mean, and percentiles of the relative error.
Text encoding by number of new starts, decode times. CoDA against the other methods on the real system and in the
simulator. Writes OUT/summary.json and OUT/table.md.
"""
import argparse
import glob
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g3_common as C  # noqa: E402

PCT = (5, 50, 95, 99)


def load(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def pstats(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return {"n": 0}
    out = {"n": int(v.size), "mean": float(v.mean()), "max": float(v.max()), "min": float(v.min())}
    for q in PCT:
        out[f"p{q}"] = float(np.percentile(v, q))
    return out


def per_run(real, sim):
    sr = real["summary"]
    mt = real["meta"]
    X = real["real"]
    n = sr["n"]
    on_r = [int(x) for x in real["req"]["ontime"]]
    r = {"id": mt["id"], "scen": mt["scen"], "lam": mt["lam"], "method": mt["method"], "tag": mt["tag"], "n": n,
         "param": mt["param"], "goodput_real": sr["goodput"], "commit_viol_real": sr["commit_viol"],
         "n_started_real": sr["n_started"], "commit_viol_rate_real": sr["commit_viol_rate"],
         "mean_batch_real": sr["mean_batch"], "calls_real": sr["calls"], "horizon_real": sr["horizon_s"],
         "goodput_inter_real": sr.get("goodput_inter"), "q_cos_ontime_real": sr.get("q_cos_ontime"),
         "mean_steps_ontime_real": sr.get("mean_steps_ontime")}
    for sv in (8, 15, 25):
        r[f"goodput_s{sv}_real"] = sr.get(f"goodput_s{sv}")
    st_r = {}
    for s in real["req"]["status"]:
        st_r[s] = st_r.get(s, 0) + 1
    r["status_real"] = st_r
    horizon = sr["horizon_s"]
    dec_total = float(sum(X["rt"]) + sum(X["rt_arr"]))
    call_total = float(sum(real["calls"]["dur"]))
    decode_total = float(sum(d[2] for d in X["dec"]))
    r["dec_total_s"] = dec_total
    r["dec_frac"] = dec_total / horizon
    r["rt_ms"] = pstats(np.asarray(X["rt"]) * 1e3)
    r["rt_arr_ms"] = pstats(np.asarray(X["rt_arr"]) * 1e3)
    r["idle_s"] = X["idle_s"]
    r["gpu_busy_frac"] = (call_total + decode_total) / horizon
    r["other_overhead_frac"] = (horizon - call_total - decode_total - X["idle_s"] - dec_total) / horizon
    r["n_replanned"] = sum(1 for v in X["nrep"] if v)
    r["n_early"] = int(sum(X["early"]))
    r["n_standard_gen"] = sum(1 for j in range(n) if X["standard"][j] and real["req"]["gen"][j] is not None)
    r["n_gen"] = sum(1 for j in range(n) if real["req"]["gen"][j] is not None)
    r["wall_guard"] = X["wall_guard"]
    r["gap_ms"] = pstats(np.asarray(X["c_gap"]) * 1e3)
    if sim is not None:
        ss = sim["summary"]
        on_s = [int(x) for x in sim["req"]["ontime"]]
        if len(on_s) != n or sim["req"]["a"] != real["req"]["a"]:
            raise RuntimeError(f"trace mismatch {mt['id']}")
        r.update({"goodput_sim": ss["goodput"], "commit_viol_sim": ss["commit_viol"], "n_started_sim": ss["n_started"],
                  "commit_viol_rate_sim": ss["commit_viol_rate"], "mean_batch_sim": ss["mean_batch"],
                  "calls_sim": ss["calls"], "goodput_inter_sim": ss.get("goodput_inter"),
                  "q_cos_ontime_sim": ss.get("q_cos_ontime"), "rt_ms_sim_mean": ss["rt_ms"]["mean"]})
        for sv in (8, 15, 25):
            r[f"goodput_s{sv}_sim"] = ss.get(f"goodput_s{sv}")
        st_s = {}
        for s in sim["req"]["status"]:
            st_s[s] = st_s.get(s, 0) + 1
        r["status_sim"] = st_s
        r["diff_pp"] = 100.0 * (r["goodput_real"] - r["goodput_sim"])
        r["diff_rel_pct"] = 100.0 * (r["goodput_real"] / r["goodput_sim"] - 1.0) if r["goodput_sim"] > 0 else None
        r["agree"] = sum(1 for j in range(n) if on_r[j] == on_s[j]) / n
        r["real_only"] = sum(1 for j in range(n) if on_r[j] and not on_s[j])
        r["sim_only"] = sum(1 for j in range(n) if on_s[j] and not on_r[j])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", default="")
    ap.add_argument("--ref_summary", default="")   # summary.json of an earlier run for a CoDA-versus-CoDA comparison
    A = ap.parse_args()
    m, qual, _ = C.load_model()
    reals = {}
    for p in sorted(glob.glob(os.path.join(A.out, "real", "*.json.gz"))):
        d = load(p)
        reals[d["meta"]["id"]] = d
    tags = A.tags.split(",") if A.tags else sorted({d["meta"]["tag"] for d in reals.values()})
    runs = []
    for rid, d in reals.items():
        sp = os.path.join(A.out, "sim", rid + ".json.gz")
        runs.append(per_run(d, load(sp) if os.path.exists(sp) else None))
    # per call
    e_unet, e_gpu, e_step, e_call, by_r = [], [], [], [], {}
    te_by = {}
    dec = []
    for rid, d in reals.items():
        if d["meta"]["tag"] not in tags:
            continue
        X, cl = d["real"], d["calls"]
        for i, nb in enumerate(cl["nb"]):
            T = m.T(nb)
            mc = T + m.TE(X["c_new"][i])
            eu = (X["c_unet"][i] - T) / T
            eg = (X["c_gpu_unet"][i] - T) / T
            es = (X["c_gpu_step"][i] - T) / T
            ec = (cl["dur"][i] - mc) / mc
            e_unet.append(eu)
            e_gpu.append(eg)
            e_step.append(es)
            e_call.append(ec)
            b = by_r.setdefault(nb, {"unet": [], "gpu": [], "call": [], "ms": [], "gpu_ms": []})
            b["unet"].append(eu)
            b["gpu"].append(eg)
            b["call"].append(ec)
            b["ms"].append(X["c_unet"][i] * 1e3)
            b["gpu_ms"].append(X["c_gpu_unet"][i] * 1e3)
            if X["c_new"][i] > 0:
                te_by.setdefault(X["c_new"][i], []).append(X["c_te"][i])
        dec += [x[2] for x in X["dec"]]
    rows_r = []
    for nb in sorted(by_r):
        b = by_r[nb]
        rows_r.append({"r": nb, "model_ms": m.T(nb) * 1e3, "real_ms": pstats(b["ms"]), "gpu_unet_ms": pstats(b["gpu_ms"]),
                       "rel_unet_pct": pstats(np.asarray(b["unet"]) * 100), "rel_gpu_pct": pstats(np.asarray(b["gpu"]) * 100),
                       "rel_call_pct": pstats(np.asarray(b["call"]) * 100)})
    te_rows = [{"new": k, "model_ms": m.TE(k) * 1e3, "real_ms": pstats(np.asarray(v) * 1e3)} for k, v in sorted(te_by.items())]
    calls = {"tags": tags, "by_r": rows_r, "pooled_unet_pct": pstats(np.asarray(e_unet) * 100),
             "pooled_gpu_pct": pstats(np.asarray(e_gpu) * 100), "pooled_step_gpu_pct": pstats(np.asarray(e_step) * 100),
             "pooled_call_pct": pstats(np.asarray(e_call) * 100),
             "abs_unet_pct_mean": float(np.mean(np.abs(e_unet)) * 100) if e_unet else None}
    decode = {"model_ms": m.t_dec1 * 1e3, "real_ms": pstats(np.asarray(dec) * 1e3)}
    # CoDA against the others
    coda_vs = []
    idx = {(r["scen"], r["lam"], r["method"], r["tag"]): r for r in runs}
    for r in runs:
        if r["method"] != "CoDA":
            continue
        for x in runs:
            if x["method"] == "CoDA" or x["scen"] != r["scen"] or x["lam"] != r["lam"] or x["tag"] != r["tag"]:
                continue
            row = {"scen": r["scen"], "lam": r["lam"], "tag": r["tag"], "other": x["method"],
                   "coda_real": r["goodput_real"], "other_real": x["goodput_real"],
                   "pp_real": 100 * (r["goodput_real"] - x["goodput_real"]),
                   "rel_real_pct": 100 * (r["goodput_real"] / x["goodput_real"] - 1) if x["goodput_real"] > 0 else None}
            if "goodput_sim" in r and "goodput_sim" in x:
                row.update({"coda_sim": r["goodput_sim"], "other_sim": x["goodput_sim"],
                            "pp_sim": 100 * (r["goodput_sim"] - x["goodput_sim"]),
                            "rel_sim_pct": 100 * (r["goodput_sim"] / x["goodput_sim"] - 1) if x["goodput_sim"] > 0 else None})
            coda_vs.append(row)
    sel = [r for r in runs if r["tag"] in tags and "agree" in r]
    overall = {}
    if sel:
        overall = {"runs": len(sel), "mean_abs_diff_pp": float(np.mean([abs(r["diff_pp"]) for r in sel])),
                   "max_abs_diff_pp": float(np.max([abs(r["diff_pp"]) for r in sel])),
                   "mean_diff_pp": float(np.mean([r["diff_pp"] for r in sel])),
                   "agree_pooled": sum(r["agree"] * r["n"] for r in sel) / sum(r["n"] for r in sel),
                   "agree_min": float(min(r["agree"] for r in sel)),
                   "dec_frac_max": float(max(r["dec_frac"] for r in sel)),
                   "dec_frac_by_method": {mm: float(np.mean([r["dec_frac"] for r in sel if r["method"] == mm]))
                                          for mm in sorted({r["method"] for r in sel})}}
    post = None
    pp = os.path.join(A.out, "post.json")
    if os.path.exists(pp):
        pj = json.load(open(pp))
        post = {"runs": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in pj["runs"].items()},
                "sample_stats": pj.get("sample_stats"), "samples": pj["samples"]}
    cal = sorted(glob.glob(os.path.join(A.out, "calib_*.json")))
    calib = json.load(open(cal[-1])) if cal else None
    tune = None
    tp = os.path.join(os.path.dirname(os.path.abspath(A.out)), "tune", "chosen.json")
    if os.path.exists(tp):
        tune = json.load(open(tp))["chosen"]
    summ = {"runs": sorted(runs, key=lambda r: (r["tag"], r["scen"], r["lam"], C.METHODS.index(r["method"])
                                                if r["method"] in C.METHODS else 9, r["id"])),
            "overall": overall, "calls": calls, "te": te_rows, "decode": decode, "coda_vs": coda_vs, "post": post,
            "calib": calib, "tune": tune, "model": {"T_ms": [m.T(r) * 1e3 for r in range(1, 33)], "dec_ms": m.t_dec1 * 1e3,
                                                     "te16_ms": m.te16 * 1e3}}
    if A.ref_summary and os.path.exists(A.ref_summary):  # this run's CoDA against the reference run's CoDA on the same traces
        ref = json.load(open(A.ref_summary))
        vs = []
        for r in runs:
            if r["method"] != "CoDA":
                continue
            old = [x for x in ref["runs"] if x["method"] == "CoDA" and x["scen"] == r["scen"] and x["lam"] == r["lam"]]
            if len(old) != 1:
                continue
            o = old[0]
            row = {"scen": r["scen"], "lam": r["lam"], "new_id": r["id"], "old_id": o["id"]}
            for k in ("goodput_real", "goodput_sim", "agree", "commit_viol_real", "n_started_real", "mean_batch_real",
                      "dec_frac", "goodput_inter_real", "goodput_s8_real", "goodput_s15_real", "goodput_s25_real",
                      "mean_steps_ontime_real"):
                row["new_" + k], row["old_" + k] = r.get(k), o.get(k)
            row["new_rt_mean_ms"], row["old_rt_mean_ms"] = r["rt_ms"].get("mean"), o["rt_ms"].get("mean")
            row["new_rt_p99_ms"], row["old_rt_p99_ms"] = r["rt_ms"].get("p99"), o["rt_ms"].get("p99")
            row["rel_goodput_real_pct"] = 100 * (r["goodput_real"] / o["goodput_real"] - 1)
            pn = (post or {}).get("runs", {}).get(r["id"], {})
            po = (ref.get("post") or {}).get("runs", {}).get(o["id"], {})
            row["new_fid_ontime"], row["old_fid_ontime"] = pn.get("fid_ontime"), po.get("fid_ontime")
            row["new_g1pair_ontime"], row["old_g1pair_ontime"] = pn.get("g1pair_ontime"), po.get("g1pair_ontime")
            vs.append(row)
        summ["vs_old"] = vs
    json.dump(summ, open(os.path.join(A.out, "summary.json"), "w"), indent=1)
    write_md(summ, os.path.join(A.out, "table.md"))
    print("ANALYZE_DONE runs=%d overall=%s" % (len(runs), json.dumps(overall)), flush=True)


def f3(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def write_md(s, path):
    L = ["## Per trace: real system and simulator", "",
         "| Trace | Method | Requests | On-time real | Sim | Diff (pp) | Diff (%) | Per-request agreement | Started-late real | Sim | Mean batch real | Sim | Decision share of wall clock | Other overhead share |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["runs"]:
        L.append(f"| {r['scen']} λ={r['lam']} {r['tag']} | {r['method']} | {r['n']} | {f3(r['goodput_real'])} | "
                 f"{f3(r.get('goodput_sim'))} | {f3(r.get('diff_pp'), 2)} | {f3(r.get('diff_rel_pct'), 2)} | "
                 f"{f3(r.get('agree'))} | {r['commit_viol_real']}/{r['n_started_real']} | "
                 f"{r.get('commit_viol_sim', '–')}/{r.get('n_started_sim', '–')} | {f3(r['mean_batch_real'], 2)} | "
                 f"{f3(r.get('mean_batch_sim'), 2)} | {100 * r['dec_frac']:.3f}% | {100 * r['other_overhead_frac']:.3f}% |")
    L += ["", "## Call time: measured against the model T(r) (S4 curve)", "",
          "| r | Calls | Model ms | Measured step mean ms | Mean rel. error % | p5 | p50 | p95 | p99 | UNet GPU time mean rel. error % | Whole call (incl. text encoding) mean rel. error % |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in s["calls"]["by_r"]:
        ru = b["rel_unet_pct"]
        L.append(f"| {b['r']} | {ru['n']} | {b['model_ms']:.1f} | {b['real_ms']['mean']:.1f} | {ru['mean']:.2f} | "
                 f"{ru['p5']:.2f} | {ru['p50']:.2f} | {ru['p95']:.2f} | {ru['p99']:.2f} | {b['rel_gpu_pct']['mean']:.2f} | "
                 f"{b['rel_call_pct']['mean']:.2f} |")
    pu = s["calls"]["pooled_unet_pct"]
    if pu.get("n"):
        L.append(f"| all | {pu['n']} | | | {pu['mean']:.2f} | {pu['p5']:.2f} | {pu['p50']:.2f} | {pu['p95']:.2f} | "
                 f"{pu['p99']:.2f} | {s['calls']['pooled_gpu_pct']['mean']:.2f} | {s['calls']['pooled_call_pct']['mean']:.2f} |")
    L += ["", "## Text encoding and decoding", "", "| Item | Count | Model ms | Measured mean ms | p50 | p95 | Max |", "|---|---|---|---|---|---|---|"]
    for t in s["te"]:
        rm = t["real_ms"]
        L.append(f"| text encoding, {t['new']} new requests | {rm['n']} | {t['model_ms']:.1f} | {rm['mean']:.1f} | {rm['p50']:.1f} | "
                 f"{rm['p95']:.1f} | {rm['max']:.1f} |")
    dm = s["decode"]["real_ms"]
    if dm.get("n"):
        L.append(f"| VAE decode (per image, incl. copy to host) | {dm['n']} | {s['decode']['model_ms']:.1f} | {dm['mean']:.1f} | "
                 f"{dm['p50']:.1f} | {dm['p95']:.1f} | {dm['max']:.1f} |")
    L += ["", "## On-time rate of CoDA against the other methods on the real system", "",
          "| Trace | Baseline | CoDA real | Baseline real | Diff (pp) | CoDA vs. it (%) | CoDA sim | Baseline sim | CoDA vs. it in sim (%) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in s["coda_vs"]:
        L.append(f"| {c['scen']} λ={c['lam']} {c['tag']} | {c['other']} | {f3(c['coda_real'])} | {f3(c['other_real'])} | "
                 f"{f3(c['pp_real'], 2)} | {f3(c['rel_real_pct'], 2)} | {f3(c.get('coda_sim'))} | {f3(c.get('other_sim'))} | "
                 f"{f3(c.get('rel_sim_pct'), 2)} |")
    if s.get("post") and s["post"].get("sample_stats"):
        ps = s["post"]["sample_stats"]
        L += ["", "## Batching does not change the image; fidelity", "",
              f"Sample of {ps['n']}: CLIP image cosine between batched and solo images min {ps['cos_min']:.5f}, mean {ps['cos_mean']:.5f}, "
              f"PSNR min {ps['psnr_min']:.2f} dB; fidelity (cosine to the G1 50-step image) batched {ps['fid_served_mean']:.4f}, "
              f"solo {ps['fid_solo_mean']:.4f}, S4 quality table {ps['q_s4_mean']:.4f}, G1 per-step mean {ps['q_g1_mean_mean']:.4f}.", "",
              "| Run | Group | Request | Steps | Standard schedule | Mean batch | Max batch | Cosine (batched vs. solo) | PSNR dB | Fidelity batched | Solo | S4 table | G1 mean | Cosine to G1 image of equal steps |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in s["post"]["samples"]:
            L.append(f"| {x['run']} | {x['group']} | {x['j']} | {x['steps']} | {x['standard']} | {x['mean_batch']:.2f} | "
                     f"{x['max_batch']} | {x['cos_served_solo']:.5f} | {x['psnr_served_solo']:.2f} | {x['fid_served']:.4f} | "
                     f"{x['fid_solo']:.4f} | {x['q_s4']:.4f} | {x['q_g1_mean']:.4f} | "
                     f"{f3(x.get('cos_solo_g1_same_step'), 5)} |")
        L += ["", "| CoDA run | Generated | On time | Mean fidelity of on-time requests | S4 table mean at equal steps | G1 mean at equal steps | G1 fidelity of the same pair at equal steps | Min pixel std | Standard schedules | Changed schedules |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in s["post"]["runs"].items():
            L.append(f"| {k} | {v['n_gen']} | {v['n_ontime']} | {f3(v['fid_ontime'], 4)} | {f3(v['q_s4_ontime'], 4)} | "
                     f"{f3(v['q_g1_mean_ontime'], 4)} | {f3(v.get('g1pair_ontime'), 4)} | {f3(v['min_pixel_std'], 1)} | "
                     f"{v['n_standard']} | {v['n_replanned']} |")
        L += ["", "| CoDA run | On time, standard schedule | Fidelity | Same-pair G1 | Diff | On time, changed schedule | Fidelity | Same-pair G1 | Diff |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, v in s["post"]["runs"].items():
            L.append(f"| {k} | {v.get('n_ontime_std', '–')} | {f3(v.get('fid_ontime_std'), 4)} | "
                     f"{f3(v.get('g1pair_ontime_std'), 4)} | {f3(v.get('dfid_ontime_std'), 4)} | {v.get('n_ontime_rep', '–')} | "
                     f"{f3(v.get('fid_ontime_rep'), 4)} | {f3(v.get('g1pair_ontime_rep'), 4)} | {f3(v.get('dfid_ontime_rep'), 4)} |")
    if s.get("post"):
        L += ["", "## Fidelity of CoDA's on-time requests by final step count (against same-pair G1 at equal steps)", "",
              "| CoDA run | Steps | On time | Real fidelity | Same-pair G1 | Diff | Std. error of diff | S4 table |", "|---|---|---|---|---|---|---|---|"]
        for k, v in s["post"]["runs"].items():
            for sv, b in sorted((v.get("by_steps") or {}).items(), key=lambda x: int(x[0])):
                if b["n"] < 3 and len(v.get("by_steps") or {}) > 6:
                    continue
                L.append(f"| {k} | {sv} | {b['n']} | {b['fid']:.4f} | {b['g1pair']:.4f} | {b['dfid']:+.4f} | "
                         f"{f3(b['se_dfid'], 4)} | {b['q_s4']:.4f} |")
    if s.get("vs_old"):
        L += ["", "## This run's CoDA against the reference run's CoDA (same traces, real system)", "",
              "| Trace | On-time this | Ref | This vs. ref | Sim this | Ref | Agreement this | Ref | Started-late this | Ref | Mean batch this | Ref | Decision share this | Ref | Decision mean ms this | Ref | p99 ms this | Ref | Fidelity this | Ref |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in s["vs_old"]:
            L.append(f"| {c['scen']} λ={c['lam']} | {f3(c['new_goodput_real'])} | {f3(c['old_goodput_real'])} | "
                     f"{c['rel_goodput_real_pct']:+.2f}% | {f3(c['new_goodput_sim'])} | {f3(c['old_goodput_sim'])} | "
                     f"{f3(c['new_agree'])} | {f3(c['old_agree'])} | {c['new_commit_viol_real']}/{c['new_n_started_real']} | "
                     f"{c['old_commit_viol_real']}/{c['old_n_started_real']} | {f3(c['new_mean_batch_real'], 2)} | "
                     f"{f3(c['old_mean_batch_real'], 2)} | {100 * c['new_dec_frac']:.3f}% | {100 * c['old_dec_frac']:.3f}% | "
                     f"{f3(c['new_rt_mean_ms'], 2)} | {f3(c['old_rt_mean_ms'], 2)} | {f3(c['new_rt_p99_ms'], 2)} | "
                     f"{f3(c['old_rt_p99_ms'], 2)} | {f3(c['new_fid_ontime'], 4)} | {f3(c['old_fid_ontime'], 4)} |")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
