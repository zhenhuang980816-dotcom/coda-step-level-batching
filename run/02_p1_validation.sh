#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# Parameters of the schemes C (k, dropping rule) and D (k, headroom) tuned on the validation seeds 100 to 102 per
# scenario and arrival rate (CPU).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd sim
"$PY" run.py --config configs/p1_val.json --out "$OUT/simulation/val" --procs "$PROCS" --tag _val
"$PY" tune_cd.py --runs "$OUT/simulation/val" --out "$OUT/simulation/val/cd_choice.json"
