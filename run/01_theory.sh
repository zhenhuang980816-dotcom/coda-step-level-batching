#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# Numerical check of Theorem 1 and Proposition 1 on random and enumerated instances (CPU).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd theory
"$PY" check.py --out "$OUT/theory" --quality ../data/quality_s4.json --procs "$PROCS"
