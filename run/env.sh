# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# Settings shared by the run scripts: the Python interpreter, the worker processes and the output folder.
#   PY=python3 PROCS=16 OUT=results bash run/03_p1.sh
PY=${PY:-python}
PROCS=${PROCS:-$(( $(getconf _NPROCESSORS_ONLN) - 1 ))}
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT=$(pwd)
OUT=${OUT:-results}
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT" ;; esac
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
