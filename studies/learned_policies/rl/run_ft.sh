#!/bin/bash
# PPO fine-tuned from the behaviour clone: one arm (KL to the clone), then the evaluations, chained.
# Usage: nohup setsid bash studies/learned_policies/rl/run_ft.sh WARMUP BETA > chain.log 2>&1 &   (it ran as run_ft.sh 25 0.1)
set -u
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO/studies/learned_policies"
W=$1; B=$2
PY=${PY:-python3}; C=rl/runs/bc_s1/best.pt; O=rl/results/ft; mkdir -p $O/r1
COMMON="--workers 12 --envs-per-worker 19 --total-steps 80000000 --wall-min 540 --val-every-min 20 --ckpt-every-min 30 --lr 1e-4 --init-ckpt $C --kl-ckpt $C --critic-warmup-updates $W --val-at-start 1"
echo "start $(date '+%F %T') warmup $W beta $B"
$PY -m rl.ppo --run-dir rl/runs/ft_kl $COMMON --kl-coef $B > $O/ft_kl.stdout 2>&1
echo "training done $(date '+%F %T')"
for a in ft_kl; do
  $PY -m rl.evaluate --ckpt rl/runs/$a/best.pt --seeds val:0-63 --seed 0 --samples 8 --out $O/${a}_best_val.jsonl > $O/${a}_best_val.stdout 2>&1; echo "val best $a rc=$?"
  $PY -m rl.evaluate --ckpt rl/runs/$a/final.pt --seeds val:0-63 --seed 0 --out $O/${a}_final_val.jsonl > $O/${a}_final_val.stdout 2>&1; echo "val final $a rc=$?"
done
R=""
for a in ft_kl; do
  if $PY -c "import torch,sys; sys.exit(0 if torch.load(sys.argv[1],map_location='cpu',weights_only=False)['update']>0 else 1)" rl/runs/$a/best.pt; then
    $PY -m rl.evaluate --ckpt rl/runs/$a/best.pt --seeds r1 --allow-r1 --seed 0 --samples 8 --out $O/r1/${a}_best.jsonl > $O/r1/${a}_best.stdout 2>&1; echo "r1 best $a rc=$?"
    $PY -m rl.evaluate --ckpt rl/runs/$a/final.pt --seeds r1 --allow-r1 --seed 0 --out $O/r1/${a}_final.jsonl > $O/r1/${a}_final.stdout 2>&1; echo "r1 final $a rc=$?"
    R="$R,$a"
  else
    echo "r1 $a skipped: best.pt is the initial clone"
  fi
done
echo "chain done $(date '+%F %T')"
