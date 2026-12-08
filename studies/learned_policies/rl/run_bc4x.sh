#!/bin/bash
# 4x-demonstration clone: train on the 1x and 4x recordings, evaluate on validation, then R1.
# The 4x recording ran first: python -m rl.demos --seeds 14000000-14004499 --out rl/results/bc/demos4x --workers 14
set -u
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO/studies/learned_policies"
PY=${PY:-python3}; O=rl/results/bc4x; mkdir -p $O/r1
echo "chain start $(date '+%F %T')"
$PY -m rl.bc --demos rl/results/bc/demos,rl/results/bc/demos4x --run-dir rl/runs/bc_s1_4x --scale 1 --epochs 30 --memmap-dir rl/runs/bc_s1_4x_mm > $O/train.stdout 2>&1; echo "train rc=$? $(date '+%T')"
$PY -m rl.evaluate --ckpt rl/runs/bc_s1_4x/best.pt --seeds val:0-63 --seed 0 --samples 8 --out $O/val_best.jsonl > $O/val_best.stdout 2>&1; echo "val rc=$?"
$PY -m rl.evaluate --ckpt rl/runs/bc_s1_4x/best.pt --seeds r1 --allow-r1 --seed 0 --samples 8 --out $O/r1/bc_s1_4x_best.jsonl > $O/r1/bc_s1_4x_best.stdout 2>&1; echo "r1 rc=$?"
rm -rf rl/runs/bc_s1_4x_mm; echo "chain done $(date '+%F %T')"
