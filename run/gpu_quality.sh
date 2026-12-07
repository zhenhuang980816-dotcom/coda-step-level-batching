#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# Quality of the generated images versus the number of denoising steps (one V100): 150 prompts x 2 seeds with the
# SD 2.1-base-zsnr UNet and the SD-Turbo text encoder and VAE, CLIP image cosine to the 50-step image and CLIP score,
# then the CMMD distance to the 75 GQA and 75 COCO reference images. Weights and prompts as in README.md (Data).
set -euo pipefail
source "$(dirname "$0")/env.sh"
W=${WEIGHTS:-weights}
cd quality
"$PY" g1_gen.py --mode full --out "$OUT/quality" --sd_turbo "$ROOT/$W/sd-turbo" \
    --zsnr "$ROOT/$W/diffbir/sd2.1-base-zsnr-laionaes5.ckpt" --clip "$ROOT/$W/clip-vit-large-patch14-336" \
    --prompts "$ROOT/data/prompts_s2.jsonl" --gqa_dir "$ROOT/data/img/gqa"
"$PY" g1_cmmd.py --g1 "$OUT/quality" --prompts "$ROOT/data/prompts_s2.jsonl" --img_root "$ROOT/data/img" \
    --clip "$ROOT/$W/clip-vit-large-patch14-336" --out "$OUT/quality/cmmd"
