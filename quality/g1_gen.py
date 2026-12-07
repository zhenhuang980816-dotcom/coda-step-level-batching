# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""SD 2.1-base-zsnr quality vs denoising steps (one V100).

Generation: DiffBIR's SD 2.1-base-zsnr checkpoint
(v-prediction, zero terminal SNR) converted to a diffusers UNet with the SD-Turbo UNet config, text encoder and VAE
from SD-Turbo (max weight difference to the SD 2.1 base components 1.8e-4), DDIM trailing, CFG 7.5, guidance_rescale 0.7,
512x512, fp16.
Prompts: the 150 image descriptions (field "p1"), 2 seeds each, generator seed 10007*seed + pid, the same initial
noise for every step count; batches of up to 16 (prompt, seed) pairs at one step count.
Per image: CLIP ViT-L/14-336 score (100*cos, clamped at 0, fp16, standard CLIPProcessor), CLIP image cosine
to the 50-step image of the same (prompt, seed), JPEG q90 bytes (PIL default subsampling), generation time
(batch wall time / batch size, includes text encoding and VAE decoding).
CMMD (Jayasumana et al., CVPR 2024): the paper's embedding (images in [0,1], bicubic resize to 336x336 without crop,
CLIP normalisation, ViT-L/14-336 image embeds in fp32, L2-normalised) and estimator
1000 * (mean k(x,x') + mean k(y,y') - 2 mean k(x,y)), k = exp(-||a-b||^2 / (2 sigma^2)), sigma = 10, all pairs
including the diagonal, computed in float64. Reference set: the GQA originals of the prompts found in GQA_DIR (the
CMMD over all 150 source images is computed by g1_cmmd.py).
Thumbnails (256x256 JPEG q85) only at 2, 8, 15 and 50 steps; no other image is stored.
"""
import argparse
import io
import json
import os
import time

import numpy as np
import torch
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--mode", default="smoke", choices=["smoke", "full"])
p.add_argument("--sd_turbo", default="weights/sd-turbo")
p.add_argument("--zsnr", default="weights/diffbir/sd2.1-base-zsnr-laionaes5.ckpt")
p.add_argument("--clip", default="weights/clip-vit-large-patch14-336")
p.add_argument("--prompts", default="data/prompts_s2.jsonl")
p.add_argument("--gqa_dir", default="data/img/gqa")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(os.path.join(a.out, "thumbs"), exist_ok=True)
dev = torch.device("cuda")
dt = torch.float16
smoke = a.mode == "smoke"
STEPS = [2, 4, 6, 8, 10, 15, 20, 25, 30, 40, 50]
THUMB_STEPS = (2, 8, 15, 50)
SEEDS = (0, 1)
SIGMA, SCALE = 10.0, 1000.0

import diffusers  # noqa: E402
import transformers  # noqa: E402
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel  # noqa: E402
from diffusers.pipelines.stable_diffusion.convert_from_ckpt import convert_ldm_unet_checkpoint  # noqa: E402
from transformers import CLIPModel, CLIPProcessor, CLIPTextModel, CLIPTokenizer  # noqa: E402

info = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "diffusers": diffusers.__version__,
        "transformers": transformers.__version__, "mode": a.mode, "batch": a.batch, "steps": STEPS, "seeds": SEEDS}
print(info, flush=True)

# ---------------- prompts and GQA references
P = [json.loads(l) for l in open(a.prompts)]
if smoke:
    P = P[:4]
gqa_paths = []
for r in P:
    nm = r["img"].split("-", 1)[1]
    cands = [os.path.join(a.gqa_dir, nm + e) for e in (".jpg", ".png", ".jpeg", ".webp")]
    gqa_paths.append(next((c for c in cands if os.path.exists(c)), None))
have_ref = all(x is not None for x in gqa_paths)
info["gqa_found"] = sum(x is not None for x in gqa_paths)
print("prompts", len(P), "gqa references found", info["gqa_found"], flush=True)

# ---------------- pipeline
t0 = time.time()
unet_t = UNet2DConditionModel.from_pretrained(a.sd_turbo, subfolder="unet", torch_dtype=dt)
ucfg = dict(unet_t.config)
del unet_t
vae = AutoencoderKL.from_pretrained(a.sd_turbo, subfolder="vae", torch_dtype=dt).to(dev).eval()
tok = CLIPTokenizer.from_pretrained(a.sd_turbo, subfolder="tokenizer")
te = CLIPTextModel.from_pretrained(a.sd_turbo, subfolder="text_encoder", torch_dtype=dt).to(dev).eval()
ck = torch.load(a.zsnr, map_location="cpu")
ck = ck.get("state_dict", ck)
zunet = UNet2DConditionModel.from_config(ucfg)
miss = zunet.load_state_dict(convert_ldm_unet_checkpoint(ck, ucfg), strict=False)
info["unet_missing"], info["unet_unexpected"] = len(miss.missing_keys), len(miss.unexpected_keys)
del ck
zunet = zunet.to(dev, dt).eval()
sch = DDIMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                    clip_sample=False, set_alpha_to_one=False, steps_offset=1, prediction_type="v_prediction",
                    rescale_betas_zero_snr=True, timestep_spacing="trailing")
pipe = StableDiffusionPipeline(vae=vae, text_encoder=te, tokenizer=tok, unet=zunet, scheduler=sch, safety_checker=None,
                               feature_extractor=None, requires_safety_checker=False).to(dev)
pipe.set_progress_bar_config(disable=True)
clipm = CLIPModel.from_pretrained(a.clip, torch_dtype=dt).to(dev).eval()
clipp = CLIPProcessor.from_pretrained(a.clip)
clip32 = CLIPModel.from_pretrained(a.clip, torch_dtype=torch.float32).to(dev).eval()
IM_MEAN = torch.tensor(clipp.image_processor.image_mean, device=dev).view(1, 3, 1, 1)
IM_STD = torch.tensor(clipp.image_processor.image_std, device=dev).view(1, 3, 1, 1)
CROP = int(clipp.image_processor.crop_size["height"])
info["load_s"] = time.time() - t0
print("ready", {k: info[k] for k in ("unet_missing", "unet_unexpected", "load_s")}, "cmmd size", CROP, flush=True)


@torch.no_grad()
def cmmd_embed(pils):
    """CMMD paper embedding: [0,1] images, bicubic resize to CROP x CROP (no crop), CLIP normalisation, fp32."""
    xs = []
    for im in pils:
        x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        xs.append(torch.nn.functional.interpolate(x.to(dev), size=(CROP, CROP), mode="bicubic"))
    x = (torch.cat(xs) - IM_MEAN) / IM_STD
    e = clip32.get_image_features(pixel_values=x)
    return (e / e.norm(dim=-1, keepdim=True)).double().cpu().numpy()


def cmmd(x, y):
    gamma = 1.0 / (2.0 * SIGMA ** 2)

    def kmean(u, v):
        d2 = (u * u).sum(1)[:, None] + (v * v).sum(1)[None, :] - 2.0 * u @ v.T
        return float(np.exp(-gamma * d2).mean())

    return SCALE * (kmean(x, x) + kmean(y, y) - 2.0 * kmean(x, y))


with torch.no_grad():
    texts = [r["p1"] for r in P]
    inp = clipp(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(dev)
    temb = clipm.get_text_features(**inp)
    temb = temb / temb.norm(dim=-1, keepdim=True)
    ntrunc = sum(len(clipp.tokenizer(t).input_ids) > 77 for t in texts)
    info["prompts_over_77_clip_tokens"] = int(ntrunc)
    ref_emb = None
    if have_ref:
        ref_emb = np.concatenate([cmmd_embed([Image.open(pth)]) for pth in gqa_paths])

pairs = [(i, sd) for i in range(len(P)) for sd in SEEDS]
recs = {}
clip_emb = {}
cmmd_emb = {}
gen_total = {}
min_std = 1e9
with torch.no_grad():
    for S in sorted(STEPS, reverse=True):
        tg = 0.0
        E, C = [], []
        for b0 in range(0, len(pairs), a.batch):
            chunk = pairs[b0:b0 + a.batch]
            gens = [torch.Generator(device=dev).manual_seed(10007 * sd + P[i]["pid"]) for i, sd in chunk]
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            ims = pipe([P[i]["p1"] for i, _ in chunk], num_inference_steps=S, guidance_scale=7.5,
                       guidance_rescale=0.7, generator=gens, height=512, width=512).images
            torch.cuda.synchronize()
            bt = time.perf_counter() - t1
            tg += bt
            ci = clipp(images=ims, return_tensors="pt").to(dev)
            e = clipm.get_image_features(pixel_values=ci.pixel_values.to(dt))
            e = e / e.norm(dim=-1, keepdim=True)
            E.append(e)
            C.append(cmmd_embed(ims))
            for (i, sd), im, ee in zip(chunk, ims, e):
                arr = np.asarray(im, dtype=np.float32)
                min_std = min(min_std, float(arr.std()))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                sc = float((100 * (ee * temb[i]).sum()).clamp(min=0))
                recs[(i, sd, S)] = {"pid": P[i]["pid"], "img": P[i]["img"], "seed": sd, "gseed": 10007 * sd + P[i]["pid"],
                                    "steps": S, "clip": sc, "jpeg_q90_bytes": len(buf.getvalue()),
                                    "gen_s_per_img": bt / len(chunk), "batch_s": bt, "batch_n": len(chunk),
                                    "pixel_std": float(arr.std()), "prompt": P[i]["p1"]}
                if S in THUMB_STEPS:
                    im.resize((256, 256), Image.Resampling.BICUBIC).save(
                        os.path.join(a.out, "thumbs", f"p{P[i]['pid']:03d}_s{sd}_n{S:02d}.jpg"), quality=85)
        clip_emb[S] = torch.cat(E)
        cmmd_emb[S] = np.concatenate(C)
        gen_total[S] = tg
        cs = np.array([recs[(i, sd, S)]["clip"] for i, sd in pairs])
        print(f"steps {S:2d}: CLIP {cs.mean():.3f}  gen {tg:.1f} s for {len(pairs)} images  "
              f"({tg / len(pairs) * 1e3:.0f} ms/img)", flush=True)

ref = clip_emb[50]
for S in STEPS:
    cos = (clip_emb[S] * ref).sum(-1).float().cpu().numpy()
    for (i, sd), c in zip(pairs, cos):
        recs[(i, sd, S)]["cos_to_50"] = float(c)

with open(os.path.join(a.out, "records.jsonl"), "w") as f:
    for S in STEPS:
        for i, sd in pairs:
            f.write(json.dumps(recs[(i, sd, S)]) + "\n")
np.savez_compressed(os.path.join(a.out, "emb.npz"), pairs=np.array([[P[i]["pid"], sd] for i, sd in pairs]),
                    steps=np.array(STEPS), text=temb.float().cpu().numpy(),
                    clip=np.stack([clip_emb[S].float().cpu().numpy() for S in STEPS]),
                    cmmd=np.stack([cmmd_emb[S] for S in STEPS]),
                    ref=ref_emb if ref_emb is not None else np.zeros((0, 1)))


# ---------------- summary
def pava(y):
    bl = []
    for v in y:
        bl.append([float(v), 1])
        while len(bl) > 1 and bl[-2][0] > bl[-1][0]:
            v2, w2 = bl.pop()
            v1, w1 = bl.pop()
            bl.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    out = []
    for v, w in bl:
        out += [v] * w
    return out


def concave_env(xs, ys):
    hull = []
    for q in zip(xs, ys):
        while len(hull) >= 2 and (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0]) <= \
                (q[1] - hull[-2][1]) * (hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append(q)
    return [float(np.interp(x, [h[0] for h in hull], [h[1] for h in hull])) for x in xs]


npr = len(P)
summ = {"info": info, "n_prompts": npr, "n_images_per_step": len(pairs), "steps": STEPS, "per_step": {},
        "gen_total_s": {str(S): gen_total[S] for S in STEPS}, "min_pixel_std": min_std}
for S in STEPS:
    st = {}
    for key in ("clip", "cos_to_50", "jpeg_q90_bytes", "gen_s_per_img"):
        v = np.array([recs[(i, sd, S)][key] for i, sd in pairs], dtype=np.float64).reshape(npr, len(SEEDS))
        st[key] = {"mean": float(v.mean()), "se_img": float(v.std(ddof=1) / np.sqrt(v.size)),
                   "se_prompt": float(v.mean(1).std(ddof=1) / np.sqrt(npr))}
        if key in ("clip", "cos_to_50"):
            v50 = np.array([recs[(i, sd, 50)][key] for i, sd in pairs], dtype=np.float64).reshape(npr, len(SEEDS))
            dpr = (v - v50).mean(1)
            st[key]["diff_to_50_mean"] = float(dpr.mean())
            st[key]["diff_to_50_se_prompt"] = float(dpr.std(ddof=1) / np.sqrt(npr))
    if have_ref:
        X = cmmd_emb[S]
        st["cmmd"] = {"pooled": cmmd(X, ref_emb), "seed0": cmmd(X[0::2], ref_emb), "seed1": cmmd(X[1::2], ref_emb)}
    summ["per_step"][str(S)] = st
for key in ("clip", "cos_to_50"):
    m = [summ["per_step"][str(S)][key]["mean"] for S in STEPS]
    iso = pava(m)
    summ[f"{key}_iso"] = iso
    summ[f"{key}_iso_concave"] = concave_env(STEPS, iso)
if have_ref:
    summ["cmmd_seed0_vs_seed1_at_50"] = cmmd(cmmd_emb[50][0::2], cmmd_emb[50][1::2])
    summ["cmmd_def"] = "1000*(mean k_xx + mean k_yy - 2 mean k_xy), RBF sigma=10, V-statistic, CLIP L/14-336 fp32"
else:
    summ["cmmd"] = "not computed: GQA originals not found"
summ["sampler"] = "DDIM trailing, v-pred, zero-SNR rescale, CFG 7.5, guidance_rescale 0.7, 512x512, fp16"
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
c50 = summ["per_step"]["50"]["clip"]["mean"]
cos50 = summ["per_step"]["50"]["cos_to_50"]["mean"]
ok = min_std > 5 and c50 > 20 and cos50 > 0.999
print(f"SANITY min_pixel_std {min_std:.1f} clip50 {c50:.2f} cos50@50 {cos50:.4f} -> {'OK' if ok else 'BAD'}", flush=True)
print("DONE" if ok else "SANITY_FAIL", flush=True)
