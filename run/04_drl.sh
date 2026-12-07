#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
# DRL baselines D2SAC and PPO for T1 and T2: training with a wall-clock budget of TMIN minutes per model (D2SAC on one
# GPU, PPO on the CPU) next to the checkpoint validation on the seeds 100 to 102, evaluation of the selected checkpoint
# on the seeds 0 to 9, then the runs are added to the P1 folder of run/03_p1.sh and the P1 tables are written.
# Training is limited by wall-clock time, so the number of updates, and with it the DRL rows, depend on the hardware.
set -euo pipefail
source "$(dirname "$0")/env.sh"
TMIN=${TMIN:-55}
D="$OUT/drl"
mkdir -p "$D/train" "$D/logs"
VDL=$(( $(date +%s) + (TMIN + 7) * 60 ))
cd drl
pids=()
for A in d2sac ppo; do
    for S in T1 T2; do
        if [ "$A" = d2sac ]; then TA="--minutes $TMIN --ckpt_every 25 --graph 1"; else TA="--minutes $TMIN --ckpt_every 50"; fi
        "$PY" train.py --algo $A --scen $S --out "$D/train/${A}_$S" $TA > "$D/logs/train_${A}_$S.log" 2>&1 &
        pids+=($!)
        "$PY" validate.py --run "$D/train/${A}_$S" --algo $A --scen $S --deadline $VDL > "$D/logs/val_${A}_$S.log" 2>&1 &
        pids+=($!)
    done
done
for p in "${pids[@]}"; do wait "$p"; done
"$PY" evaluate.py --train_root "$D/train" --out "$D/eval" --procs "$PROCS" --seeds 0:9
"$PY" ../sim/metrics.py --out "$D/eval" --order D2SAC,PPO,D2SAC-g99,PPO-ent
"$PY" summarize.py --out "$D"
# add the DRL runs to P1 with the start-step record of the other schemes, then the P1 tables
cd ../sim
"$PY" augment_start.py --src "$D/eval" --dst "$OUT/simulation/main" --schemes D2SAC,PPO --fill D2SAC,PPO --procs "$PROCS"
"$PY" metrics.py --out "$OUT/simulation/main" --order CoDA,CoDA-M1,CoDA-edf_lrw,F-drop,F-defer,E,D,C,B,A,BD-roll-full,TS,ET,GAO,D2SAC,PPO
"$PY" sweep_tables.py --out "$OUT/simulation/main" --tag P1
