#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# Certificate gap of Proposition 1 at every decision of the CoDA runs of P1, recomputed independently (CPU).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd sim
"$PY" cert_stats.py --ref "$OUT/simulation/main" --out "$OUT/simulation/cert" --job new --procs "$PROCS"
