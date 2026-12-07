#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-06
# GPU prototype on one V100 (Fig. 3): the baselines' parameters tuned in the simulator on the validation seeds, the
# runs of mode full (Batch Denoising, Tuned EDF-k, EDF without batching, ORCA, and the CoDA configuration in
# prototype/selected_coda.json) on the 200 s prefixes of four seed-0 traces, mode r2 with the CoDA of the paper on the
# same traces, the replay of every run in the simulator and the analyses. Needs run/gpu_quality.sh (the 50-step
# images of the same prompts and seeds) and the weights of README.md (Data).
set -euo pipefail
source "$(dirname "$0")/env.sh"
W=${WEIGHTS:-weights}
G="$OUT/prototype"
M="--sd_turbo $ROOT/$W/sd-turbo --zsnr $ROOT/$W/diffbir/sd2.1-base-zsnr-laionaes5.ckpt
   --clip $ROOT/$W/clip-vit-large-patch14-336 --prompts $ROOT/data/prompts_s2.jsonl --g1 $OUT/quality"
mkdir -p "$G/tune"
cd prototype
# tuning in the simulator (CPU)
"$PY" g3_sim.py tune --out "$G/tune" --procs "$PROCS"
# mode full
"$PY" g3_serve.py --mode full --out "$G/full" --tune "$G/tune/chosen.json" $M
"$PY" g3_sim.py simrun --mode full --out "$G/full" --tune "$G/tune/chosen.json" --procs "$PROCS"
"$PY" g3_analyze.py --out "$G/full"
# mode r2: CoDA of the paper; the other methods are taken from mode full
"$PY" g3_sim.py simrun --mode r2 --out "$G/r2" --procs "$PROCS"
"$PY" g3_serve.py --mode r2 --out "$G/r2" --tune "$G/tune/chosen.json" $M
for f in "$G"/full/real/*.json.gz; do case "$f" in *_CoDA.json.gz) ;; *) ln -sf "$f" "$G/r2/real/" ;; esac; done
for f in "$G"/full/sim/*.json.gz; do case "$f" in *_CoDA.json.gz) ;; *) ln -sf "$f" "$G/r2/sim/" ;; esac; done
"$PY" g3_analyze.py --out "$G/r2" --ref_summary "$G/full/summary.json"
