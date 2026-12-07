#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# Per-call time of the UNet versus the number of latents, VAE decode and text encoder on one V100 for SD 2.1 at 512^2
# and 768^2 and SD 1.5 at 512^2 (the two files of data/ used by the sweep P5 come from this script).
set -euo pipefail
source "$(dirname "$0")/env.sh"
W=${WEIGHTS:-weights}
cd timing
"$PY" bench.py --mode full --gpu_tag v100 --weights "$ROOT/$W" --out "$OUT/timing"
