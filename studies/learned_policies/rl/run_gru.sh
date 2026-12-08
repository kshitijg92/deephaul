#!/bin/bash
# GRU clone at the 4x clone's data: train, evaluate on validation, then R1.
set -u
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO/studies/learned_policies"
PY=${PY:-python3}; O=rl/results/gru; mkdir -p $O/r1
echo "chain start $(date '+%F %T')"
$PY -m rl.bc_rnn --demos rl/results/bc/demos,rl/results/bc/demos4x --run-dir rl/runs/gru_4x --epochs 30 --patience 3 > $O/train.stdout 2>&1; echo "train rc=$? $(date '+%T')"
$PY -m rl.evaluate --ckpt rl/runs/gru_4x/best.pt --seeds val:0-63 --seed 0 --samples 8 --out $O/val_best.jsonl > $O/val_best.stdout 2>&1; echo "val rc=$?"
$PY -m rl.evaluate --ckpt rl/runs/gru_4x/best.pt --seeds r1 --allow-r1 --seed 0 --samples 8 --out $O/r1/gru_4x_best.jsonl > $O/r1/gru_4x_best.stdout 2>&1; echo "r1 rc=$?"
echo "chain done $(date '+%F %T')"
