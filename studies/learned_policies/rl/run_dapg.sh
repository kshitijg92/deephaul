#!/bin/bash
# BC-anchored PPO: three arms in parallel from the 8x clone with A2's control configuration plus a BC loss,
# then the evaluator (validation, R1) on final.pt.
set -u
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO/studies/learned_policies"
PY=${PY:-python3}; C=rl/runs/bc_s1_8x/best.pt; O=rl/results/dapg; mkdir -p $O/r1
echo "start $(date '+%F %T')"
COMMON="--workers 4 --envs-per-worker 37 --total-steps 11366400 --anneal-lr 0 --lr 1e-4 --val-seeds 0 --ckpt-every-min 999 --init-ckpt $C --kl-ckpt $C --kl-coef 0.1 --ent-coef 0.01 --separate-critic 1 --critic-warmup-updates 60 --bc-demos rl/runs/dapg_demos --bc-batch 512"
$PY -m rl.ppo --run-dir rl/runs/dapg_bc1 $COMMON --bc-coef 1.0 > $O/dapg_bc1.stdout 2>&1 &
$PY -m rl.ppo --run-dir rl/runs/dapg_bc4 $COMMON --bc-coef 4.0 > $O/dapg_bc4.stdout 2>&1 &
$PY -m rl.ppo --run-dir rl/runs/dapg_bc1lin $COMMON --bc-coef 1.0 --bc-decay linear > $O/dapg_bc1lin.stdout 2>&1 &
wait; echo "training done $(date +%T)"
for a in bc1 bc4 bc1lin; do
  cp rl/runs/dapg_$a/train.jsonl $O/dapg_${a}_train.jsonl
  $PY -m rl.evaluate --ckpt rl/runs/dapg_$a/final.pt --seeds val:0-63 --seed 0 --samples 8 --out $O/dapg_${a}_val.jsonl > $O/dapg_${a}_val.stdout 2>&1; echo "$a val rc=$?"
done
for a in bc1 bc4 bc1lin; do
  $PY -m rl.evaluate --ckpt rl/runs/dapg_$a/final.pt --seeds r1 --allow-r1 --seed 0 --samples 8 --out $O/r1/dapg_${a}_final.jsonl > $O/r1/dapg_${a}.stdout 2>&1; echo "$a r1 rc=$?"
done
echo "chain done $(date '+%F %T')"
