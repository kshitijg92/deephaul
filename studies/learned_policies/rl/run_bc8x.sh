#!/bin/bash
# 8x-demonstration clone: record, train (patience 3, disk memmap), evaluate on validation, then R1.
set -u
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO/studies/learned_policies"
PY=${PY:-python3}; O=rl/results/bc8x; mkdir -p $O/r1 rl/results/bc/demos8x
echo "chain start $(date '+%F %T')"
$PY -m rl.demos --seeds 13000000-13005999 --out rl/results/bc/demos8x --workers 14 > rl/results/bc/demos8x.stdout 2>&1; echo "demos rc=$? $(tail -n 1 rl/results/bc/demos8x.stdout)"
$PY -m rl.bc --demos rl/results/bc/demos,rl/results/bc/demos4x,rl/results/bc/demos8x --run-dir rl/runs/bc_s1_8x --scale 1 --epochs 30 \
  --patience 3 --train-fit 0 --memmap-dir rl/runs/bc_s1_8x_mm > $O/train.stdout 2>&1; echo "train rc=$? $(date '+%T')"
$PY -m rl.evaluate --ckpt rl/runs/bc_s1_8x/best.pt --seeds val:0-63 --seed 0 --samples 8 --out $O/val_best.jsonl > $O/val_best.stdout 2>&1; echo "val rc=$?"
$PY -m rl.evaluate --ckpt rl/runs/bc_s1_8x/best.pt --seeds r1 --allow-r1 --seed 0 --samples 8 --out $O/r1/bc_s1_8x_best.jsonl > $O/r1/bc_s1_8x_best.stdout 2>&1; echo "r1 rc=$?"
rm -rf rl/runs/bc_s1_8x_mm; echo "chain done $(date '+%F %T')"
