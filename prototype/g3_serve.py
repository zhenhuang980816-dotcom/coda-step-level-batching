# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""GPU prototype (G3): real step-level continuous batching on one V100.

A request trace (prefix of the simulator's 300 s trace, see g3_common.trace) is replayed in wall-clock time and served
with the real SD 2.1-base-zsnr UNet, with the weights, sampler and generation settings of G1 (quality/g1_gen.py): DiffBIR
ckpt converted to a diffusers UNet with the SD-Turbo config, SD-Turbo text encoder and VAE, DDIM trailing,
v-prediction, zero-SNR rescale, CFG 7.5, guidance_rescale 0.7, 512x512, fp16, attention by diffusers' default SDPA.

One call = one UNet forward over the members (2 latents each with CFG), every member at its own timestep (per-sample
timestep tensor), then CFG, guidance rescale and the DDIM update per member (vectorised, the same fp16 operations as
diffusers' DDIMScheduler.step, with per-member alpha coefficients). A request follows the DDIM trailing table of its own
step count s_j (timestep t, update to t - 1000 // s_j, as diffusers). If a scheduler changes the target of a request that
has already started (CoDA's M3, BD-roll's step caps), the remaining steps are re-spaced from the request's current noise
level c: t_i = round((c + 1)(R - i) / R) - 1, i = 0..R-1, each step updating to the next t (last one to alpha_0).
Text encoding of the requests that start in a call (their prompts in one text-encoder batch; the empty-prompt embedding
for CFG is computed once), VAE decoding per image after the last step (uint8 image copied to the host). A request that
is finished early (BD-roll "finish") is decoded from its last x0 prediction.

Request j uses G1's (prompt, seed) pair number j mod 300 (prompt index (j mod 300) // 2, seed (j mod 300) % 2, initial
noise from torch.Generator("cuda").manual_seed(10007 * seed + pid), as G1); the noise is drawn before the run starts.

Scheduling decisions come from the simulator's schedulers (../sim, read-only) through an adapter that uses
the simulator's state object (engine.State, engine.Log) and the engine's loop order with st.now = wall clock since the
run start: on_tick -> arrivals with a <= now (on_arrival after each) -> wait for the next arrival if the queue is empty
-> decide -> apply removals, targets, early finishes -> real call -> decode the requests that reached their target.
Arrivals are seen only when the GPU is free (between calls), as in the engine. Decisions run synchronously between calls
and their time is part of the wall clock. Downlink is not real: engine.finalize applies the simulator's downlink model
(preemptive EDF) to the measured generation-completion times.

Before the runs: one warm-up call per batch size 1..32 and a calibration of the call, decode and text-encoder times.
After the runs (--post 1): CLIP ViT-L/14-336 fidelity (image cosine to G1's 50-step image of the same pair) of every
generated image of the CoDA runs, and the batching check: sampled requests are regenerated alone (batch 1) with the
same prompt, seed and executed timestep sequence, and compared with the image served in the batched run.

python g3_serve.py --mode smoke|full|r2 --out OUT [--tune TUNE/chosen.json] [--post 1]
"""
import argparse
import bisect
import gc
import gzip
import json
import os
import socket
import sys
import time
import traceback

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g3_common as C  # noqa: E402  (puts the simulator snapshot on sys.path)
import engine as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="smoke", choices=["smoke", "full", "r2"])
ap.add_argument("--out", required=True)
ap.add_argument("--tune", default="")
ap.add_argument("--post", type=int, default=1)
ap.add_argument("--sd_turbo", default="weights/sd-turbo")
ap.add_argument("--zsnr", default="weights/diffbir/sd2.1-base-zsnr-laionaes5.ckpt")
ap.add_argument("--clip", default="weights/clip-vit-large-patch14-336")
ap.add_argument("--prompts", default="data/prompts_s2.jsonl")
ap.add_argument("--g1", default="results/quality")
ap.add_argument("--reserve", type=float, default=480.0)   # seconds kept for the post phase and the CPU steps
A = ap.parse_args()
OUT = A.out
for _sub in ("real", "lat"):
    os.makedirs(os.path.join(OUT, _sub), exist_ok=True)
T_START = time.time()
DEADLINE = float(os.environ.get("AM_DEADLINE", "0") or 0)
JOB = os.environ.get("PBS_JOBID", "nojob").split(".")[0]


def say(*x):
    print(f"[{time.time() - T_START:7.1f}s]", *x, flush=True)


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


dev = torch.device("cuda")
dt = torch.float16
torch.set_num_threads(2)
GUIDE, RESCALE, SIDE = 7.5, 0.7, 64
NS = 300

import diffusers  # noqa: E402
import transformers  # noqa: E402
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel  # noqa: E402
from diffusers.pipelines.stable_diffusion.convert_from_ckpt import convert_ldm_unet_checkpoint  # noqa: E402
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import rescale_noise_cfg  # noqa: E402
from transformers import CLIPTextModel, CLIPTokenizer  # noqa: E402

PLAN = C.build_plan(A.mode, A.tune or None)
INFO = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "diffusers": diffusers.__version__,
        "transformers": transformers.__version__, "numpy": np.__version__, "host": socket.gethostname(), "job": JOB,
        "mode": A.mode, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "sampler": "DDIM trailing, v-pred, zero-SNR rescale, CFG 7.5, guidance_rescale 0.7, 512x512, fp16"}
import hashlib  # noqa: E402
INFO["sim_snapshot"] = os.path.basename(C.SIM)
INFO["coda_sha256"] = hashlib.sha256(open(os.path.join(C.SIM, "policies", "coda.py"), "rb").read()).hexdigest()
say(INFO)
say("plan", [r["id"] for r in PLAN])

# ---------------------------------------------------------------- models (as G1)
t0 = time.time()
_ut = UNet2DConditionModel.from_pretrained(A.sd_turbo, subfolder="unet", torch_dtype=dt)
UCFG = dict(_ut.config)
del _ut
vae = AutoencoderKL.from_pretrained(A.sd_turbo, subfolder="vae", torch_dtype=dt).to(dev).eval()
tok = CLIPTokenizer.from_pretrained(A.sd_turbo, subfolder="tokenizer")
te = CLIPTextModel.from_pretrained(A.sd_turbo, subfolder="text_encoder", torch_dtype=dt).to(dev).eval()
_ck = torch.load(A.zsnr, map_location="cpu")
_ck = _ck.get("state_dict", _ck)
unet = UNet2DConditionModel.from_config(UCFG)
_miss = unet.load_state_dict(convert_ldm_unet_checkpoint(_ck, UCFG), strict=False)
INFO["unet_missing"], INFO["unet_unexpected"] = len(_miss.missing_keys), len(_miss.unexpected_keys)
del _ck
unet = unet.to(dev, dt).eval()
INFO["attn_processor"] = type(list(unet.attn_processors.values())[0]).__name__
sch = DDIMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                    clip_sample=False, set_alpha_to_one=False, steps_offset=1, prediction_type="v_prediction",
                    rescale_betas_zero_snr=True, timestep_spacing="trailing")
INFO["load_s"] = time.time() - t0
say("models ready", {k: INFO[k] for k in ("unet_missing", "unet_unexpected", "attn_processor", "load_s")})

# DDIM coefficient tables (as DDIMScheduler.step: 0-dim float32 alphas, powers in float32, used against fp16 tensors)
AC = sch.alphas_cumprod.float()
FIN = sch.final_alpha_cumprod.float().view(1)
ACP = torch.cat([FIN, AC])                    # index t + 1, t = -1 -> final alpha
SA = (AC ** 0.5).to(dev, dt)
SB = ((1 - AC) ** 0.5).to(dev, dt)
SPA = (ACP ** 0.5).to(dev, dt)
SPB = ((1 - ACP) ** 0.5).to(dev, dt)
_TAB = {}


def tab(R):
    """DDIM trailing table of diffusers for R steps: [(t, t - 1000 // R)]"""
    if R not in _TAB:
        sch.set_timesteps(R)
        ts = [int(t) for t in sch.timesteps.cpu().tolist()]
        if len(ts) != R:
            raise RuntimeError(f"timestep table {R}: {len(ts)}")
        _TAB[R] = [(t, t - 1000 // R) for t in ts]
    return _TAB[R]


for _r in range(1, 51):
    tab(_r)


def respace(c, rem):
    """remaining rem steps from the current noise level c (> 0) down to alpha_0"""
    top = c + 1
    tms = [max(int(round(top * (rem - i) / rem)) - 1, 0) for i in range(rem)]
    return [(tms[i], tms[i + 1] if i + 1 < rem else -1) for i in range(rem)]


P = [json.loads(l) for l in open(A.prompts)]
if len(P) != 150:
    raise RuntimeError("expected 150 prompts")


def pair_of(j):
    q = j % NS
    i, sd = q // 2, q % 2
    return q, int(P[i]["pid"]), sd, P[i]["p1"]


USE_MASK = bool(getattr(te.config, "use_attention_mask", False))


@torch.no_grad()
def encode(texts):
    """StableDiffusionPipeline.encode_prompt, positive branch"""
    ti = tok(texts, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt")
    am = ti.attention_mask.to(dev) if USE_MASK else None
    return te(ti.input_ids.to(dev), attention_mask=am)[0].to(dt)


UNC = encode([""])


def noise(pid, sd):
    g = torch.Generator(device=dev).manual_seed(10007 * sd + pid)
    return torch.randn((1, 4, SIDE, SIDE), generator=g, device=dev, dtype=dt)


EV = [torch.cuda.Event(enable_timing=True) for _ in range(3)]


@torch.no_grad()
def step(x, c, tm, tp, ev=False):
    """one denoising step for B members: x (B,4,64,64), c (B,77,1024), model timesteps tm, update targets tp (-1 = end)"""
    B = x.shape[0]
    tmv = torch.tensor(tm, dtype=torch.long, device=dev)
    tpi = torch.tensor([t + 1 for t in tp], dtype=torch.long, device=dev)
    if ev:
        EV[0].record()
    out = unet(torch.cat([x, x]), torch.cat([tmv, tmv]),
               encoder_hidden_states=torch.cat([UNC.expand(B, -1, -1), c])).sample
    if ev:
        EV[1].record()
    u, ct = out.chunk(2)
    g = u + GUIDE * (ct - u)
    g = rescale_noise_cfg(g, ct, guidance_rescale=RESCALE)
    sa, sb = SA[tmv].view(B, 1, 1, 1), SB[tmv].view(B, 1, 1, 1)
    spa, spb = SPA[tpi].view(B, 1, 1, 1), SPB[tpi].view(B, 1, 1, 1)
    x0 = sa * x - sb * g
    eps = sa * g + sb * x
    xn = spa * x0 + spb * eps
    if ev:
        EV[2].record()
    return xn, x0


SF = vae.config.scaling_factor


@torch.no_grad()
def decode_u8(z):
    """vae.decode + VaeImageProcessor.postprocess (denormalise in fp16, x255 in float32, round) -> (1,3,512,512) uint8"""
    img = vae.decode(z / SF).sample
    img = (img / 2 + 0.5).clamp(0, 1)
    return (img.float() * 255).round().to(torch.uint8)


def to_pil(u8):
    return Image.fromarray(u8[0].permute(1, 2, 0).cpu().numpy())


# ---------------------------------------------------------------- warm-up and calibration
@torch.no_grad()
def calibrate():
    rng = np.random.default_rng(0)
    xs = [torch.randn((1, 4, SIDE, SIDE), device=dev, dtype=dt) for _ in range(32)]
    cs = encode([P[i]["p1"] for i in range(32)])
    cl = [cs[i:i + 1] for i in range(32)]

    def tt(r):
        tm = rng.integers(1, 1000, r).tolist()
        return tm, [t - 40 if t >= 40 else -1 for t in tm]

    for r in range(1, 33):
        step(torch.cat(xs[:r]), torch.cat(cl[:r]), *tt(r))
    for _ in range(3):
        decode_u8(xs[0]).cpu()
        encode(["a photo"])
    torch.cuda.synchronize()
    out = {"unet": [], "vae": [], "te": [], "warm": 2, "reps": 6}
    for r in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        ws, gu, gs = [], [], []
        for it in range(8):
            tm, tp = tt(r)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            x = torch.cat(xs[:r]) if r > 1 else xs[0]
            c = torch.cat(cl[:r]) if r > 1 else cl[0]
            step(x, c, tm, tp, ev=True)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if it >= 2:
                ws.append(t2 - t1)
                gu.append(EV[0].elapsed_time(EV[1]) / 1e3)
                gs.append(EV[0].elapsed_time(EV[2]) / 1e3)
        out["unet"].append({"requests": r, "latents": 2 * r, "mean_s": float(np.mean(ws)), "std_s": float(np.std(ws)),
                            "gpu_unet_mean_s": float(np.mean(gu)), "gpu_step_mean_s": float(np.mean(gs))})
    ws, wv = [], []
    for it in range(12):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        decode_u8(xs[it % 32]).cpu()
        t2 = time.perf_counter()
        vae.decode(xs[it % 32] / SF)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        if it >= 2:
            ws.append(t2 - t1)
            wv.append(t3 - t2)
    out["vae"].append({"images": 1, "mean_s": float(np.mean(ws)), "std_s": float(np.std(ws)),
                       "vae_only_mean_s": float(np.mean(wv))})
    for mcount in (1, 2, 4, 8):
        ws = []
        for it in range(12):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            encode([P[(it * 8 + i) % 150]["p1"] for i in range(mcount)])
            torch.cuda.synchronize()
            if it >= 2:
                ws.append(time.perf_counter() - t1)
        out["te"].append({"prompts": mcount, "mean_s": float(np.mean(ws)), "std_s": float(np.std(ws))})
    return out


# ---------------------------------------------------------------- one served run
class Req:
    def __init__(self, n):
        self.pair = [pair_of(j) for j in range(n)]
        self.lat = [noise(p[1], p[2]) for p in self.pair]
        self.x0 = [None] * n
        self.cond = [None] * n
        self.lvl = [1000] * n
        self.plan = [None] * n
        self.ptgt = [None] * n
        self.seq = [[] for _ in range(n)]
        self.nrep = [0] * n
        self.tgt0 = [None] * n    # target when the request took its first step
        self.final = {}
        self.early = {}


def serve(run, m, qual, bits):
    tr, sc, skey = C.trace(run["scen"], run["lam"], run["seed"], run["hcut"], bits)
    sched = C.make_sched(run["method"], run["param"])
    st = E.State(m, tr, qual, skey)
    log = E.Log(st.n)
    R = Req(st.n)
    X = {"c_te": [], "c_unet": [], "c_gpu_unet": [], "c_gpu_step": [], "c_new": [], "c_gap": [], "c_rt": [],
         "dec": [], "idle_s": 0.0, "seen": [None] * st.n, "wall_guard": False}
    sched.reset(st)
    torch.cuda.synchronize()
    Q, n, a = st.Q, st.n, st.a
    key = (lambda j: st.a[j]) if sched.order == "arrival" else (lambda j: st.d[j])
    pc = time.perf_counter
    tmax = run["hcut"] + 90.0
    S = {"last_end": 0.0, "last_rt": 0.0}
    load0 = os.getloadavg()

    def wait_until(t):
        t_in = clk()
        while True:
            r_ = t - clk()
            if r_ <= 0:
                break
            if r_ > 0.002:
                time.sleep(r_ - 0.0015)
        t_out = clk()
        X["idle_s"] += t_out - t_in
        S["last_end"] = t_out

    def remove(j, status):
        st.inq[j] = False
        Q.remove(j)
        log.status[j] = status

    def decode(fin):
        fin.sort(key=lambda j: st.d[j])
        for j in fin:
            t1 = clk()
            early = R.lvl[j] > 0
            z = R.x0[j] if early else R.lat[j]
            host = decode_u8(z).cpu()          # the image leaves the GPU (synchronises)
            t2 = clk()
            log.gen[j] = t2
            log.status[j] = "gen"
            st.inq[j] = False
            Q.remove(j)
            log.busy += t2 - t1
            X["dec"].append([j, t1, t2 - t1, int(early)])
            R.final[j] = z[0].cpu().numpy()
            R.early[j] = int(early)
            del host
            st.now = t2
        S["last_end"] = clk()

    def apply(dc, arrival):
        if dc is None:
            return
        for j in dc.reject:
            if st.inq[j]:
                remove(j, "rejected" if j == arrival else "removed")
        for j in dc.drop:
            if st.inq[j]:
                remove(j, "dropped")
        if dc.targets:
            for j, s in dc.targets.items():
                if st.inq[j]:
                    st.tgt[j] = max(int(s), st.done[j] + 1)
        if dc.share:
            for j, v in dc.share.items():
                st.share[j] = float(v)
        if dc.finish:
            fin = [j for j in dc.finish if st.inq[j]]
            if fin:
                decode(fin)

    def ensure(j):
        tgt, done = st.tgt[j], st.done[j]
        if R.ptgt[j] != tgt:
            rem = tgt - done
            if done == 0:
                R.plan[j] = list(tab(tgt))
            else:
                R.plan[j] = respace(R.lvl[j], rem)
                R.nrep[j] += 1
            R.ptgt[j] = tgt
        if len(R.plan[j]) != tgt - done:
            raise RuntimeError(f"plan length j={j} {len(R.plan[j])} vs {tgt - done}")

    def call(batch, k):
        nb = len(batch)
        if nb > st.bmax or len(set(batch)) != nb:
            raise RuntimeError(f"bad batch {batch}")
        t_call = clk()
        newst = []
        for j in batch:
            if not st.inq[j]:
                raise RuntimeError(f"member {j} not in queue")
            if not st.started[j]:
                st.started[j] = True
                log.start[j] = t_call
                newst.append(j)
        if newst:
            emb = encode([R.pair[j][3] for j in newst])
            for i, j in enumerate(newst):
                R.cond[j] = emb[i:i + 1]
            torch.cuda.synchronize()
        t1 = clk()
        tm, tp = [], []
        for j in batch:
            ensure(j)
            if st.done[j] == 0:
                R.tgt0[j] = st.tgt[j]
            u_, v_ = R.plan[j][0]
            tm.append(u_)
            tp.append(v_)
        x = torch.cat([R.lat[j] for j in batch]) if nb > 1 else R.lat[batch[0]]
        c = torch.cat([R.cond[j] for j in batch]) if nb > 1 else R.cond[batch[0]]
        xn, x0 = step(x, c, tm, tp, ev=True)
        for i, j in enumerate(batch):
            R.lat[j] = xn[i:i + 1]
            R.x0[j] = x0[i:i + 1]
            R.lvl[j] = tp[i]
            R.seq[j].append((tm[i], tp[i]))
            R.plan[j].pop(0)
        torch.cuda.synchronize()
        t2 = clk()
        dur = t2 - t_call
        log.c_t.append(t_call)
        log.c_nb.append(nb)
        log.c_dur.append(dur)
        log.c_k.append(int(k) if k is not None else nb)
        log.c_mem.extend(batch)
        X["c_te"].append(t1 - t_call)
        X["c_unet"].append(t2 - t1)
        X["c_gpu_unet"].append(EV[0].elapsed_time(EV[1]) / 1e3)
        X["c_gpu_step"].append(EV[0].elapsed_time(EV[2]) / 1e3)
        X["c_new"].append(len(newst))
        X["c_gap"].append(t_call - S["last_end"])
        X["c_rt"].append(S["last_rt"])
        log.busy += dur
        log.calls += 1
        log.bsum += nb
        st.now = t2
        S["last_end"] = t2
        fin = []
        for j in batch:
            st.done[j] += 1
            if st.done[j] >= st.tgt[j]:
                fin.append(j)
        if fin:
            decode(fin)

    gc.collect()
    gc.disable()
    T0 = pc()

    def clk():
        return pc() - T0

    nxt = 0
    with torch.inference_mode():
        while True:
            if clk() > tmax:
                X["wall_guard"] = True
                for j in list(Q):
                    remove(j, "stuck")
                break
            st.now = clk()
            apply(sched.on_tick(st), None)
            st.now = clk()
            while nxt < n and a[nxt] <= st.now:
                i = nxt
                nxt += 1
                st.arr_t.append(a[i])
                st.arr_s.append(st.smin[i])
                bisect.insort(Q, i, key=key)
                st.inq[i] = True
                X["seen"][i] = st.now
                t1 = pc()
                dc = sched.on_arrival(st, i)
                log.rt_arr.append(pc() - t1)
                apply(dc, i)
            if not Q:
                if nxt >= n:
                    break
                wait_until(a[nxt])
                continue
            st.now = clk()
            t1 = pc()
            dc = sched.decide(st)
            rt = pc() - t1
            log.rt.append(rt)
            S["last_rt"] = rt
            apply(dc, None)
            if not Q:
                continue
            if not dc.batch:
                tn = a[nxt] if nxt < n else E.INF
                if dc.wake is not None and dc.wake > st.now:
                    tn = min(tn, dc.wake)
                if tn < E.INF:
                    wait_until(tn)
                    log.idle_jumps += 1
                    continue
                for j in list(Q):
                    remove(j, "stuck")
                break
            call(dc.batch, dc.k)
    st.now = clk()
    gc.enable()
    res = E.finalize(st, log, sched, C.DL_MODE, qual, True)
    res["meta"] = {"id": run["id"], "scen": run["scen"], "lam": run["lam"], "seed": run["seed"], "hcut": run["hcut"],
                   "method": run["method"], "param": run["param"], "tag": run["tag"], "n": st.n, "H_sim": C.H_SIM,
                   "dl_mode": C.DL_MODE, "kind": "real", "info": INFO, "job": JOB,
                   "loadavg_start": load0, "loadavg_end": os.getloadavg(),
                   "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2 ** 30}
    real = dict(X)
    real["rt"] = log.rt
    real["rt_arr"] = log.rt_arr
    real["seq"] = R.seq
    real["nrep"] = R.nrep
    real["tgt0"] = R.tgt0
    real["pair"] = [[p[0], p[1], p[2]] for p in R.pair]
    real["early"] = [R.early.get(j, 0) for j in range(st.n)]
    real["standard"] = [int(len(R.seq[j]) > 0 and R.seq[j] == tab(len(R.seq[j]))) for j in range(st.n)]
    res["real"] = real
    js = sorted(R.final)
    lat = {"j": np.array(js, np.int64),
           "z": np.stack([R.final[j] for j in js]) if js else np.zeros((0, 4, SIDE, SIDE), np.float16),
           "early": np.array([R.early[j] for j in js], np.int64)}
    del R
    return res, lat


def save_run(rid, res, lat):
    p = os.path.join(OUT, "real", rid + ".json.gz")
    with gzip.open(p + ".tmp", "wt") as f:
        json.dump(res, f, default=_js)
    os.replace(p + ".tmp", p)
    np.savez(os.path.join(OUT, "lat", rid + ".npz"), **lat)


# ---------------------------------------------------------------- post phase: fidelity and the batching check
def post(m, qual):
    from transformers import CLIPModel, CLIPProcessor
    say("post: loading CLIP")
    clipm = CLIPModel.from_pretrained(A.clip, torch_dtype=dt).to(dev).eval()
    clipp = CLIPProcessor.from_pretrained(A.clip)
    g1 = np.load(os.path.join(A.g1, "emb.npz"))
    g1_steps = [int(s) for s in g1["steps"]]
    g1_clip = g1["clip"].astype(np.float64)
    g1_pairs = g1["pairs"]
    g1sum = json.load(open(os.path.join(A.g1, "summary.json")))
    g1_curve = g1sum.get("cos_to_50_iso_concave")
    g1_mean = [g1sum["per_step"][str(s)]["cos_to_50"]["mean"] for s in g1_steps]
    i50 = g1_steps.index(50)
    g1_pair = np.einsum("sqd,qd->sq", g1_clip, g1_clip[i50])   # G1 fidelity of every (pair, step), uniform DDIM table

    def g1_pair_at(s, q):
        return float(np.interp(s, g1_steps, g1_pair[:, q]))

    q_s4 = qual.tab["cos"]
    for q in range(NS):
        _, pid, sd, _ = pair_of(q)
        if int(g1_pairs[q][0]) != pid or int(g1_pairs[q][1]) != sd:
            raise RuntimeError(f"G1 pair order mismatch at {q}")

    @torch.no_grad()
    def clip_emb(pils):
        out = []
        for b0 in range(0, len(pils), 16):
            ci = clipp(images=pils[b0:b0 + 16], return_tensors="pt").to(dev)
            e = clipm.get_image_features(pixel_values=ci.pixel_values.to(dt))
            out.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def g1_interp(s, curve):
        return float(np.interp(s, g1_steps, curve))

    def load(rid):
        with gzip.open(os.path.join(OUT, "real", rid + ".json.gz"), "rt") as f:
            doc = json.load(f)
        lz = np.load(os.path.join(OUT, "lat", rid + ".npz"))
        return doc, {int(j): (lz["z"][i], int(lz["early"][i])) for i, j in enumerate(lz["j"])}

    def mean_batch_of(doc):
        cl = doc["calls"]
        sb = [0] * doc["meta"]["n"]
        cnt = [0] * doc["meta"]["n"]
        mx = [0] * doc["meta"]["n"]
        pos = 0
        for nb in cl["nb"]:
            for j in cl["mem"][pos:pos + nb]:
                sb[j] += nb
                cnt[j] += 1
                mx[j] = max(mx[j], nb)
            pos += nb
        return [sb[j] / cnt[j] if cnt[j] else 0.0 for j in range(len(sb))], mx

    res = {"runs": {}, "samples": [], "g1_steps": g1_steps, "g1_mean": g1_mean, "g1_iso_concave": g1_curve,
           "q_s4_cos": q_s4.tolist(), "clip": A.clip}
    done_ids = [r["id"] for r in PLAN if os.path.exists(os.path.join(OUT, "real", r["id"] + ".json.gz"))]
    coda_ids = [r["id"] for r in PLAN if r["method"] == "CoDA" and r["id"] in done_ids]
    b_ids = [r["id"] for r in PLAN if r["method"] == "B" and r["id"] in done_ids]
    served_emb = {}
    with torch.inference_mode():
        # fidelity of every generated image of the CoDA runs
        for rid in coda_ids:
            doc, Z = load(rid)
            rq, real = doc["req"], doc["real"]
            js = sorted(Z)
            pils, stds = [], []
            for j in js:
                u8 = decode_u8(torch.from_numpy(Z[j][0]).to(dev, dt)[None])
                stds.append(float(u8.float().std()))
                pils.append(to_pil(u8))
            E_ = clip_emb(pils) if pils else np.zeros((0, 768))
            rows = []
            for i, j in enumerate(js):
                q = real["pair"][j][0]
                s = int(rq["steps"][j])
                std_ = bool(real["standard"][j])
                row = {"j": j, "q": q, "steps": s, "ontime": int(rq["ontime"][j]), "fid": float(E_[i] @ g1_clip[i50, q]),
                       "q_g1_pair": g1_pair_at(s, q), "tgt0": (real.get("tgt0") or [None] * (j + 1))[j],
                       "pixel_std": stds[i], "standard": int(std_), "nrep": real["nrep"][j], "early": Z[j][1],
                       "q_s4": float(q_s4[min(s, len(q_s4) - 1)]), "q_g1_mean": g1_interp(s, g1_mean),
                       "q_g1_curve": g1_interp(s, g1_curve) if g1_curve else None}
                if std_ and s in g1_steps:
                    row["cos_g1_same_step"] = float(E_[i] @ g1_clip[g1_steps.index(s), q])
                rows.append(row)
                served_emb[(rid, j)] = E_[i]
            on = [r_ for r_ in rows if r_["ontime"]]
            res["runs"][rid] = {"rows": rows, "n_gen": len(rows), "n_ontime": len(on),
                                "fid_ontime": float(np.mean([r_["fid"] for r_ in on])) if on else None,
                                "q_s4_ontime": float(np.mean([r_["q_s4"] for r_ in on])) if on else None,
                                "q_g1_mean_ontime": float(np.mean([r_["q_g1_mean"] for r_ in on])) if on else None,
                                "min_pixel_std": min(stds) if stds else None,
                                "n_standard": sum(r_["standard"] for r_ in rows),
                                "n_replanned": sum(1 for r_ in rows if r_["nrep"] > 0)}
            for nm, sub in (("std", [r_ for r_ in on if r_["standard"]]), ("rep", [r_ for r_ in on if r_["nrep"] > 0])):
                res["runs"][rid][f"n_ontime_{nm}"] = len(sub)
                res["runs"][rid][f"fid_ontime_{nm}"] = float(np.mean([r_["fid"] for r_ in sub])) if sub else None
                res["runs"][rid][f"g1pair_ontime_{nm}"] = float(np.mean([r_["q_g1_pair"] for r_ in sub])) if sub else None
                res["runs"][rid][f"dfid_ontime_{nm}"] = (float(np.mean([r_["fid"] - r_["q_g1_pair"] for r_ in sub]))
                                                         if sub else None)
            res["runs"][rid]["g1pair_ontime"] = float(np.mean([r_["q_g1_pair"] for r_ in on])) if on else None
            res["runs"][rid]["by_steps"] = {}   # on-time requests by final step count (the tiers when M3 is off)
            for sv in sorted({r_["steps"] for r_ in on}):
                sub = [r_ for r_ in on if r_["steps"] == sv]
                res["runs"][rid]["by_steps"][str(sv)] = {
                    "n": len(sub), "fid": float(np.mean([r_["fid"] for r_ in sub])),
                    "g1pair": float(np.mean([r_["q_g1_pair"] for r_ in sub])),
                    "dfid": float(np.mean([r_["fid"] - r_["q_g1_pair"] for r_ in sub])),
                    "se_dfid": float(np.std([r_["fid"] - r_["q_g1_pair"] for r_ in sub], ddof=1) / np.sqrt(len(sub)))
                    if len(sub) > 1 else None,
                    "q_s4": float(np.mean([r_["q_s4"] for r_ in sub]))}
            say("post fidelity", rid, {k: v for k, v in res["runs"][rid].items() if k != "rows"})
        # batching check: sampled requests regenerated alone with the same prompt, seed and timestep sequence
        nper = 5 if A.mode in ("full", "r2") else 3
        picks = []
        for ri, rid in enumerate(coda_ids):
            doc, _ = load(rid)
            mb, mx = mean_batch_of(doc)
            cand = [j for j in range(doc["meta"]["n"]) if doc["req"]["gen"][j] is not None and mb[j] >= 2.0]
            rng = np.random.default_rng(20261120 + ri)
            sel = sorted(rng.choice(cand, size=min(nper, len(cand)), replace=False).tolist()) if cand else []
            picks += [(rid, j, "CoDA", mb[j], mx[j]) for j in sel]
        if b_ids:
            best = None
            for rid in b_ids:
                doc, _ = load(rid)
                if best is None or doc["summary"]["mean_batch"] > best[1]:
                    best = (rid, doc["summary"]["mean_batch"])
            doc, _ = load(best[0])
            mb, mx = mean_batch_of(doc)
            cand = [j for j in range(doc["meta"]["n"]) if doc["req"]["gen"][j] is not None]
            cand = sorted(cand, key=lambda j: -mb[j])[:max(4 * nper, 1)]
            rng = np.random.default_rng(20261121)
            sel = sorted(rng.choice(cand, size=min(nper, len(cand)), replace=False).tolist()) if cand else []
            picks += [(best[0], j, "B-extra", mb[j], mx[j]) for j in sel]
        for rid, j, grp, mbj, mxj in picks:
            doc, Z = load(rid)
            real = doc["real"]
            q, pid, sd = real["pair"][j]
            prompt = pair_of(q)[3]
            seq = [tuple(x) for x in real["seq"][j]]
            z_srv, early = Z[j]
            u8_srv = decode_u8(torch.from_numpy(z_srv).to(dev, dt)[None])
            lat = noise(pid, sd)
            cond = encode([prompt])
            x0 = None
            for tm_, tp_ in seq:
                lat, x0 = step(lat, cond, [tm_], [tp_])
            z_solo = x0 if early else lat
            u8_solo = decode_u8(z_solo)
            e2 = clip_emb([to_pil(u8_srv), to_pil(u8_solo)])
            dif = (u8_srv.float() - u8_solo.float())
            mse = float((dif ** 2).mean())
            s = len(seq)
            std_ = bool(real["standard"][j])
            row = {"run": rid, "group": grp, "j": j, "q": q, "pid": pid, "seed": sd, "steps": s, "standard": int(std_),
                   "nrep": real["nrep"][j], "early": early, "mean_batch": mbj, "max_batch": mxj,
                   "cos_served_solo": float(e2[0] @ e2[1]),
                   "psnr_served_solo": float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else float("inf"),
                   "max_abs_pixel_diff": float(dif.abs().max()),
                   "latent_max_abs_diff": float((torch.from_numpy(z_srv).to(dev).float() - z_solo[0].float()).abs().max()),
                   "fid_served": float(e2[0] @ g1_clip[i50, q]), "fid_solo": float(e2[1] @ g1_clip[i50, q]),
                   "q_g1_pair": g1_pair_at(s, q), "tgt0": (real.get("tgt0") or [None] * (j + 1))[j],
                   "q_s4": float(q_s4[min(s, len(q_s4) - 1)]), "q_g1_mean": g1_interp(s, g1_mean),
                   "ontime": int(doc["req"]["ontime"][j])}
            if std_ and s in g1_steps:
                row["cos_solo_g1_same_step"] = float(e2[1] @ g1_clip[g1_steps.index(s), q])
                row["cos_served_g1_same_step"] = float(e2[0] @ g1_clip[g1_steps.index(s), q])
            res["samples"].append(row)
            say("post sample", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})
    sm = [r_ for r_ in res["samples"] if r_["group"] == "CoDA"]
    if sm:
        res["sample_stats"] = {"n": len(sm), "cos_min": min(r_["cos_served_solo"] for r_ in sm),
                               "cos_mean": float(np.mean([r_["cos_served_solo"] for r_ in sm])),
                               "psnr_min": min(r_["psnr_served_solo"] for r_ in sm),
                               "fid_served_mean": float(np.mean([r_["fid_served"] for r_ in sm])),
                               "fid_solo_mean": float(np.mean([r_["fid_solo"] for r_ in sm])),
                               "q_s4_mean": float(np.mean([r_["q_s4"] for r_ in sm])),
                               "q_g1_mean_mean": float(np.mean([r_["q_g1_mean"] for r_ in sm])),
                               "n_g1_same_step": sum(1 for r_ in sm if "cos_solo_g1_same_step" in r_)}
    json.dump(res, open(os.path.join(OUT, "post.json"), "w"), indent=1, default=_js)
    say("post done", res.get("sample_stats"))


# ---------------------------------------------------------------- main
def main():
    m, qual, bits = C.load_model()
    with torch.inference_mode():
        cal = calibrate()
    cal["info"] = INFO
    json.dump(cal, open(os.path.join(OUT, f"calib_{JOB}.json"), "w"), indent=1)
    say("calibration", {"unet_ms": {u["requests"]: round(u["mean_s"] * 1e3, 1) for u in cal["unet"]},
                        "model_ms": {u["requests"]: round(m.T(u["requests"]) * 1e3, 1) for u in cal["unet"]},
                        "vae_ms": round(cal["vae"][0]["mean_s"] * 1e3, 1),
                        "te_ms": {t["prompts"]: round(t["mean_s"] * 1e3, 1) for t in cal["te"]}})
    nerr = 0
    for run in PLAN:
        rid = run["id"]
        if os.path.exists(os.path.join(OUT, "real", rid + ".json.gz")):
            say("skip (done)", rid)
            continue
        if DEADLINE and time.time() + run["hcut"] + 30.0 > DEADLINE - A.reserve:
            say("skip (deadline)", rid)
            continue
        say("RUN", rid, run["param"])
        try:
            torch.cuda.reset_peak_memory_stats()
            res, lat = serve(run, m, qual, bits)
            save_run(rid, res, lat)
            s = res["summary"]
            X = res["real"]
            say("DONE", rid, f"n={s['n']} goodput={s['goodput']:.4f} calls={s['calls']} batch={s['mean_batch']:.2f} "
                f"horizon={s['horizon_s']:.1f}s viol={s['commit_viol']}/{s['n_started']} rt_mean={s['rt_ms']['mean']:.2f}ms "
                f"rt_max={s['rt_ms']['max']:.1f}ms idle={X['idle_s']:.1f}s replanned={sum(1 for v in X['nrep'] if v)} "
                f"early={sum(X['early'])} guard={X['wall_guard']}")
        except Exception:
            nerr += 1
            say("ERROR", rid, traceback.format_exc())
            gc.enable()
    if A.post:
        try:
            post(m, qual)
        except Exception:
            nerr += 1
            say("ERROR post", traceback.format_exc())
    say(f"ALL_DONE errors={nerr}")


main()
