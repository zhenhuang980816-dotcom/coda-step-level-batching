# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""CMMD of the generated images (one V100): reference embeddings for the 150 source images of the prompts
(75 GQA testdev images and 75 COCO val2014 images, in IMG_ROOT/gqa and IMG_ROOT/pope)
and CMMD of the stored generated-image embeddings of g1_gen.py (G1_DIR/emb.npz, key "cmmd") against them.

Same CMMD embedding as g1_gen.py: images in [0,1], bicubic resize to 336x336 without crop, CLIP normalisation,
ViT-L/14-336 image embeds in fp32, L2-normalised; estimator 1000*(mean k_xx + mean k_yy - 2 mean k_xy), RBF sigma 10,
all pairs including the diagonal, float64. Reported per step: pooled (300 generated vs 150 references), each seed
(150 vs 150), and the GQA and COCO halves (generated images of those prompts vs their own references), plus the
seed0-vs-seed1 floor at 50 steps and the reference-half-vs-reference-half value (GQA vs COCO originals).
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--g1", default="results/quality")
ap.add_argument("--prompts", default="data/prompts_s2.jsonl")
ap.add_argument("--img_root", default="data/img")
ap.add_argument("--clip", default="weights/clip-vit-large-patch14-336")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda")
SIGMA, SCALE = 10.0, 1000.0

P = {json.loads(l)["pid"]: json.loads(l) for l in open(a.prompts)}
E = np.load(os.path.join(a.g1, "emb.npz"))
pairs = E["pairs"].tolist()
steps = E["steps"].tolist()
pids = []
for pid, sd in pairs:
    if pid not in pids:
        pids.append(pid)
paths, dsets = [], []
for pid in pids:
    ds, nm = P[pid]["img"].split("-", 1)
    cands = [os.path.join(a.img_root, ds, nm + e) for e in (".jpg", ".png", ".jpeg", ".webp")]
    pth = next((c for c in cands if os.path.exists(c)), None)
    assert pth is not None, (pid, P[pid]["img"])
    paths.append(pth)
    dsets.append(ds)
print("references", len(paths), {d: dsets.count(d) for d in set(dsets)}, flush=True)

clipp = CLIPProcessor.from_pretrained(a.clip)
clip32 = CLIPModel.from_pretrained(a.clip, torch_dtype=torch.float32).to(dev).eval()
IM_MEAN = torch.tensor(clipp.image_processor.image_mean, device=dev).view(1, 3, 1, 1)
IM_STD = torch.tensor(clipp.image_processor.image_std, device=dev).view(1, 3, 1, 1)
CROP = int(clipp.image_processor.crop_size["height"])


@torch.no_grad()
def cmmd_embed(pils):
    xs = []
    for im in pils:
        x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        xs.append(torch.nn.functional.interpolate(x.to(dev), size=(CROP, CROP), mode="bicubic"))
    x = (torch.cat(xs) - IM_MEAN) / IM_STD
    e = clip32.get_image_features(pixel_values=x)
    return (e / e.norm(dim=-1, keepdim=True)).double().cpu().numpy()


def cmmd(x, y):
    g = 1.0 / (2.0 * SIGMA ** 2)

    def km(u, v):
        d2 = (u * u).sum(1)[:, None] + (v * v).sum(1)[None, :] - 2.0 * u @ v.T
        return float(np.exp(-g * d2).mean())

    return SCALE * (km(x, x) + km(y, y) - 2.0 * km(x, y))


ref = np.concatenate([cmmd_embed([Image.open(p)]) for p in paths])
gq = np.array([d == "gqa" for d in dsets])
pi_gqa = [i for i, (pid, sd) in enumerate(pairs) if dsets[pids.index(pid)] == "gqa"]
pi_coco = [i for i, (pid, sd) in enumerate(pairs) if dsets[pids.index(pid)] != "gqa"]
res = {"n_ref": len(paths), "n_ref_gqa": int(gq.sum()), "n_ref_coco": int((~gq).sum()), "per_step": {}}
for si, st in enumerate(steps):
    X = E["cmmd"][si]
    res["per_step"][str(st)] = {"pooled": cmmd(X, ref), "seed0": cmmd(X[0::2], ref), "seed1": cmmd(X[1::2], ref),
                                "gqa_half": cmmd(X[pi_gqa], ref[gq]), "coco_half": cmmd(X[pi_coco], ref[~gq])}
    print(st, {k: round(v, 4) for k, v in res["per_step"][str(st)].items()}, flush=True)
i50 = steps.index(50)
res["floor_seed0_vs_seed1_at_50"] = cmmd(E["cmmd"][i50][0::2], E["cmmd"][i50][1::2])
res["ref_gqa_vs_ref_coco"] = cmmd(ref[gq], ref[~gq])
res["def"] = "1000*(mean k_xx + mean k_yy - 2 mean k_xy), RBF sigma=10, V-statistic, CLIP L/14-336 fp32, 336x336 bicubic"
json.dump(res, open(os.path.join(a.out, "cmmd.json"), "w"), indent=1)
np.savez_compressed(os.path.join(a.out, "ref_emb.npz"), ref=ref, pids=np.array(pids), dsets=np.array(dsets))
print("floor", res["floor_seed0_vs_seed1_at_50"], "ref gqa vs coco", res["ref_gqa_vs_ref_coco"], flush=True)
print("DONE", flush=True)
