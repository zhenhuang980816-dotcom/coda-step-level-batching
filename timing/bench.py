# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Per-call timing of the denoising UNet vs number of latents (step-level batching), VAE decode vs number
of images, text encoder vs number of prompts, and GPU power per latent count, for several (model, resolution)
combinations on one GPU.

Timing method (the same as for data/timing_v100_s4.json): random latents, a different
random timestep for every sample in the batch (step-level continuous batching), warm-up 3 calls, mean / std / min of 10
calls with a CUDA sync after each call, fp16, diffusers default SDPA processor (AttnProcessor2_0).
Power: after the timing pass, a separate pass per latent count runs back-to-back calls for >= PW_S seconds while
nvidia-smi samples the GPU every 100 ms; samples in the first PW_SKIP seconds of each window are dropped.
Output: one JSON per combination, same layout as data/timing_v100_s4.json ({"info", "timing": {"unet", "vae", "te"}}) plus
power fields in each unet entry and "fit" / "ratios" sections (affine fit over 2..64 latents, batch-8 ratios).
"""
import argparse
import datetime
import json
import os
import socket
import subprocess
import threading
import time

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--mode", default="smoke", choices=["smoke", "full"])
p.add_argument("--gpu_tag", required=True)                     # a100 | v100 (used in file names)
p.add_argument("--combos", default="")                        # e.g. sd21-512+sd21-768+sd15-512 (default by mode)
p.add_argument("--weights", default="weights")
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
smoke = a.mode == "smoke"
MODEL_DIR = {"sd21": "sd-turbo", "sd15": "sd15"}               # sd21 = SD 2.1 architecture (SD-Turbo weights)
combos = a.combos or ("sd21-512" if smoke else "sd21-512+sd21-768+sd15-512")
combos = [(c.split("-")[0], int(c.split("-")[1])) for c in combos.split("+")]
BS_UNET = [1, 2, 4] if smoke else [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64]
BS_VAE = [1, 2] if smoke else [1, 2, 4, 8]
BS_TE = [1, 2, 16]
WARM, REPS = 3, (3 if smoke else 10)
PW_S, PW_MIN_CALLS, PW_SKIP = (3.0 if smoke else 6.0), 3, 1.5
dev = torch.device("cuda")
dt = torch.float16
T_START = time.time()


def say(*x):
    print(f"[{time.time() - T_START:7.1f}s]", *x, flush=True)


import diffusers  # noqa: E402
import transformers  # noqa: E402
from diffusers import AutoencoderKL, UNet2DConditionModel  # noqa: E402
from transformers import CLIPTextModel, CLIPTokenizer  # noqa: E402

props = torch.cuda.get_device_properties(0)
torch_uuid = None
try:
    torch_uuid = "GPU-" + str(props.uuid)
except Exception:  # older torch without uuid
    pass
base_info = {"gpu": torch.cuda.get_device_name(0), "gpu_total_GiB": props.total_memory / 2**30, "torch": torch.__version__,
             "diffusers": diffusers.__version__, "transformers": transformers.__version__, "mode": a.mode,
             "host": socket.gethostname(), "pbs_jobid": os.environ.get("PBS_JOBID", ""),
             "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "torch_uuid": torch_uuid,
             "warm": WARM, "reps": REPS, "dtype": "fp16", "timesteps": "per-sample random in [0, 1000)",
             "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
             "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled()}
say(base_info)


# ---------------- power sampler (nvidia-smi, timestamps from nvidia-smi itself) ----------------
def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _probe_field(field):
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        return r.returncode == 0 and _f(r.stdout.strip().splitlines()[0].strip()) is not None
    except Exception:
        return False


class PowerSampler:
    def __init__(self):
        self.has_instant = _probe_field("power.draw.instant")
        self.fields = ["uuid", "power.draw", "clocks.sm", "temperature.gpu"] + (["power.draw.instant"] if self.has_instant else [])
        self.samples = []          # (epoch_s, uuid, power_draw, clock_sm, temp, power_instant)
        self.lock = threading.Lock()
        self.mode, self.proc, self.err, self.stop = None, None, None, False

    def _add(self, ts, vals):
        rec = (ts, vals[0], _f(vals[1]), _f(vals[2]), _f(vals[3]), _f(vals[4]) if len(vals) > 4 else None)
        with self.lock:
            self.samples.append(rec)

    def start_lms(self):
        self.mode = "lms"
        try:
            self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp," + ",".join(self.fields),
                                          "--format=csv,noheader,nounits", "-lms", "100"],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except Exception as e:
            self.err = repr(e)
            return
        threading.Thread(target=self._read_lms, daemon=True).start()

    def _read_lms(self):
        for line in self.proc.stdout:
            parts = [s.strip() for s in line.strip().split(",")]
            if len(parts) < 1 + len(self.fields):
                continue
            try:
                ts = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            except ValueError:
                continue
            self._add(ts, parts[1:])

    def switch_to_poll(self):
        if self.proc is not None:
            self.proc.kill()
        self.mode = "poll"
        threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        cmd = ["nvidia-smi", "--query-gpu=" + ",".join(self.fields), "--format=csv,noheader,nounits"]
        while not self.stop:
            t0 = time.time()
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                t1 = time.time()
                for line in r.stdout.strip().splitlines():
                    parts = [s.strip() for s in line.split(",")]
                    if len(parts) >= len(self.fields):
                        self._add(0.5 * (t0 + t1), parts)
            except Exception as e:
                self.err = repr(e)
                t1 = time.time()
            time.sleep(max(0.0, 0.1 - (t1 - t0)))

    def n(self):
        with self.lock:
            return len(self.samples)

    def wait_cover(self, t_end, timeout=20.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                if self.samples and max(s[0] for s in self.samples) >= t_end:
                    return True
            time.sleep(0.2)
        return False

    def target_uuid(self):
        with self.lock:
            uu = sorted({s[1] for s in self.samples})
        if torch_uuid and torch_uuid in uu:
            return torch_uuid, uu
        if len(uu) == 1:
            return uu[0], uu
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
        if cvd.startswith("GPU-") and cvd in uu:
            return cvd, uu
        return None, uu

    def window(self, t0, t1, uuid):
        with self.lock:
            ss = [s for s in self.samples if t0 <= s[0] <= t1 and s[1] == uuid]
        col = 5 if self.has_instant else 2
        pw = [s[col] for s in ss if s[col] is not None]
        pa = [s[2] for s in ss if s[2] is not None]
        clk = [s[3] for s in ss if s[3] is not None]
        tmp = [s[4] for s in ss if s[4] is not None]
        return pw, pa, clk, tmp


sampler = PowerSampler()
sampler.start_lms()


def sync_time(fn, warm, reps):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.mean(ts)), float(np.std(ts)), float(np.min(ts))


def power_window(fn):
    fn()
    torch.cuda.synchronize()
    t0, k = time.time(), 0
    while True:
        fn()
        torch.cuda.synchronize()
        k += 1
        if time.time() - t0 >= PW_S and k >= PW_MIN_CALLS:
            break
    t1 = time.time()
    return t0, t1, k


def fit_and_ratios(unet_rows):
    T = {e["latents"]: e["mean_s"] for e in unet_rows if not e.get("oom")}
    xs = [n for n in sorted(T) if 2 <= n <= 64]
    fit = {}
    if len(xs) >= 2:
        x = np.array(xs, float)
        y = np.array([T[n] for n in xs])
        b, a0 = np.polyfit(x, y, 1)
        pred = a0 + b * x
        fit = {"range_latents": [xs[0], xs[-1]], "n_points": len(xs), "a_s": float(a0), "b_s_per_latent": float(b),
               "alpha_cfg_s": float(a0), "beta_cfg_s_per_request": float(2 * b),
               "alpha_over_beta_cfg": float(a0 / (2 * b)),
               "r2": float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)),
               "max_abs_rel_resid": float(np.max(np.abs(y - pred) / y))}
    r = {}
    if 1 in T and 8 in T:
        r["b8_over_b1_per_image_noCFG"] = (T[8] / 8) / T[1]
    if 2 in T and 16 in T:
        r["b8_over_b1_per_image_CFG"] = (T[16] / 8) / T[2]
    if 2 in T and 8 in T:
        r["b4_over_b1_per_image_CFG"] = (T[8] / 4) / T[2]
    if 2 in T and 64 in T:
        r["b32_over_b1_per_image_CFG"] = (T[64] / 32) / T[2]
    if 64 in T:
        r["per_latent_at_64_s"] = T[64] / 64
    r["per_request_cfg"] = [{"requests": n // 2, "latents": n, "mean_s": T[n]} for n in sorted(T) if n % 2 == 0]
    return fit, r


loaded, unet, vae, tok, te = None, None, None, None, None
idle = None
for model, res in combos:
    if loaded != model:
        del unet, vae, te
        torch.cuda.empty_cache()
        t0 = time.time()
        path = os.path.join(a.weights, MODEL_DIR[model])
        unet = UNet2DConditionModel.from_pretrained(path, subfolder="unet", torch_dtype=dt).to(dev).eval()
        vae = AutoencoderKL.from_pretrained(path, subfolder="vae", torch_dtype=dt).to(dev).eval()
        tok = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(path, subfolder="text_encoder", torch_dtype=dt).to(dev).eval()
        load_s = time.time() - t0
        loaded = model
        say("loaded", model, path, f"{load_s:.1f}s", type(list(unet.attn_processors.values())[0]).__name__)
    if idle is None:                              # first combination: check the sampler, then 4 s of idle power
        if sampler.n() == 0:
            time.sleep(3.0)
        if sampler.n() == 0:
            say("nvidia-smi -lms gave no samples, switching to polling", sampler.err)
            sampler.switch_to_poll()
            time.sleep(1.0)
        torch.cuda.synchronize()
        ti0 = time.time()
        time.sleep(4.0)
        idle = (ti0 + 1.0, time.time())
    hw = res // 8
    cross = unet.config.cross_attention_dim
    info = dict(base_info, model=model, weights=os.path.join(a.weights, MODEL_DIR[model]), resolution=res,
                latent_shape=[4, hw, hw], cross_attention_dim=cross, load_s=load_s,
                attn_processor=type(list(unet.attn_processors.values())[0]).__name__,
                power_mode=sampler.mode, power_field=("power.draw.instant" if sampler.has_instant else "power.draw"),
                power_window_min_s=PW_S, power_window_skip_s=PW_SKIP, power_min_calls=PW_MIN_CALLS)
    say("combo", model, res, "latent", hw, "cross", cross)
    timing = {"unet": [], "vae": [], "te": []}
    g = torch.Generator(device=dev).manual_seed(0)
    with torch.no_grad():
        # ---- timing pass ----
        for b in BS_UNET:
            try:
                x = torch.randn(b, 4, hw, hw, device=dev, dtype=dt, generator=g)
                tt = torch.randint(0, 1000, (b,), device=dev)
                eh = torch.randn(b, 77, cross, device=dev, dtype=dt, generator=g)
                torch.cuda.reset_peak_memory_stats()
                m, s, mn = sync_time(lambda: unet(x, tt, encoder_hidden_states=eh).sample, WARM, REPS)
                pk = torch.cuda.max_memory_allocated() / 2**30
                timing["unet"].append({"latents": b, "mean_s": m, "std_s": s, "min_s": mn, "peak_GiB": pk})
                say(f"unet {model}-{res} b={b} {m*1e3:.1f} ms (+-{s*1e3:.1f}) per-latent {m/b*1e3:.2f} ms peak {pk:.1f} GiB")
                del x, tt, eh
            except torch.cuda.OutOfMemoryError:
                say(f"unet {model}-{res} b={b} OOM")
                timing["unet"].append({"latents": b, "oom": True})
                torch.cuda.empty_cache()
                break
        for b in BS_VAE:
            try:
                z = torch.randn(b, 4, hw, hw, device=dev, dtype=dt, generator=g)
                torch.cuda.reset_peak_memory_stats()
                m, s, mn = sync_time(lambda: vae.decode(z / vae.config.scaling_factor).sample, WARM, REPS)
                pk = torch.cuda.max_memory_allocated() / 2**30
                timing["vae"].append({"images": b, "mean_s": m, "std_s": s, "min_s": mn, "peak_GiB": pk})
                say(f"vae {model}-{res} b={b} {m*1e3:.1f} ms per-image {m/b*1e3:.1f} ms peak {pk:.1f} GiB")
                del z
            except torch.cuda.OutOfMemoryError:
                say(f"vae {model}-{res} b={b} OOM")
                timing["vae"].append({"images": b, "oom": True})
                torch.cuda.empty_cache()
                break
        for b in BS_TE:
            ids = tok(["a photo of a cat"] * b, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(dev)
            m, s, mn = sync_time(lambda: te(ids)[0], WARM, REPS)
            timing["te"].append({"prompts": b, "mean_s": m, "std_s": s, "min_s": mn})
            say(f"te {model}-{res} b={b} {m*1e3:.1f} ms")
        torch.cuda.empty_cache()
        # ---- power pass ----
        for e in timing["unet"]:
            if e.get("oom"):
                continue
            b = e["latents"]
            x = torch.randn(b, 4, hw, hw, device=dev, dtype=dt, generator=g)
            tt = torch.randint(0, 1000, (b,), device=dev)
            eh = torch.randn(b, 77, cross, device=dev, dtype=dt, generator=g)
            t0, t1, k = power_window(lambda: unet(x, tt, encoder_hidden_states=eh).sample)
            e["pw_t0"], e["pw_t1"], e["pw_calls"] = t0, t1, k
            e["pw_call_mean_s"] = (t1 - t0) / k
            del x, tt, eh
    covered = sampler.wait_cover(max(e.get("pw_t1", 0) for e in timing["unet"]) + 0.15)
    uuid, uu = sampler.target_uuid()
    pi, _, _, _ = sampler.window(idle[0], idle[1], uuid) if uuid else ([], [], [], [])
    p_idle = float(np.mean(pi)) if pi else None
    info.update(power_uuid=uuid, power_uuids_seen=uu, power_samples_covered=covered, power_idle_W=p_idle,
                power_idle_samples=len(pi), power_sampler_err=sampler.err)
    for e in timing["unet"]:
        if "pw_t0" not in e:
            continue
        pw, pa, clk, tmp = sampler.window(e["pw_t0"] + PW_SKIP, e["pw_t1"], uuid) if uuid else ([], [], [], [])
        e["pw_samples_W"] = pw
        if pw:
            e["power_W"] = float(np.mean(pw))
            e["power_draw_avg_field_W"] = float(np.mean(pa)) if pa else None
            e["energy_J_per_call"] = e["power_W"] * e["pw_call_mean_s"]
            e["energy_dyn_J_per_call"] = (e["power_W"] - p_idle) * e["pw_call_mean_s"] if p_idle is not None else None
            e["clock_sm_MHz_mean"] = float(np.mean(clk)) if clk else None
            e["temp_C_max"] = float(np.max(tmp)) if tmp else None
            say(f"power {model}-{res} b={e['latents']} {e['power_W']:.1f} W over {len(pw)} samples, "
                f"{e['pw_calls']} calls of {e['pw_call_mean_s']*1e3:.1f} ms, {e['energy_J_per_call']:.2f} J/call, "
                f"sm {e['clock_sm_MHz_mean']} MHz")
        else:
            say(f"power {model}-{res} b={e['latents']} no samples")
    fit, ratios = fit_and_ratios(timing["unet"])
    out = {"info": info, "timing": timing, "fit": fit, "ratios": ratios}
    name = f"timing_{'smoke_' if smoke else ''}{a.gpu_tag}_{model}_{res}.json"
    json.dump(out, open(os.path.join(a.out, name), "w"), indent=1)
    say("fit", {k: v for k, v in fit.items()}, "ratios", {k: v for k, v in ratios.items() if k != "per_request_cfg"})
    say("wrote", name)
sampler.stop = True
if sampler.proc is not None:
    sampler.proc.kill()
say("DONE")
