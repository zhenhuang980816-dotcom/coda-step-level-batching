#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# Unit tests of the simulator on hand-checkable instances (CPU, a few minutes).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd sim
"$PY" tests/test_units.py
