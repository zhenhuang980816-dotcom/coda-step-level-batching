#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# Main setting P1 (T1 and T2, seeds 0 to 9): CoDA, its two ablations and every baseline except the DRL schemes, and
# the LP upper bound (CPU; BD-roll-full dominates the time). Needs run/02_p1_validation.sh. The DRL runs are added to
# the same folder by run/04_drl.sh, which then writes the tables of P1.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd sim
"$PY" run.py --config configs/p1_main.json --out "$OUT/simulation/main" --procs "$PROCS" \
    --schemes CoDA,CoDA-M1,CoDA-edf_lrw,F-drop,F-defer,E,D,C,B,A,TS,ET,GAO,BD-roll-full \
    --point_grid "$OUT/simulation/val/cd_choice.json"
