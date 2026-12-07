#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# Sweeps P2 to P8 (seeds 0 to 4) with the adaptive rate grids, and their tables (CPU, the longest step).
set -euo pipefail
source "$(dirname "$0")/env.sh"
X="$OUT/simulation/sweeps"
cd sim
"$PY" sweep2.py --out "$X" --groups ref,P2,P3,P4,P5,P6,P7,P8 --procs "$PROCS" --p1 "$OUT/simulation/main"
"$PY" metrics.py --out "$X"
"$PY" sweep_tables.py --out "$X" --tag P2P8 --params "@$X/params.json"
