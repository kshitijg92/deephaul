#!/bin/bash
# Diagnosis chain: wait for the A1 critic fit, check the policy is unchanged, run A1, then the A2 arms.
set -u
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO/studies/learned_policies"
PY=${PY:-python3}; C=rl/runs/bc_s1_8x/best.pt; O=rl/results/diag
until [ -f rl/runs/diag_critic8x/final.pt ]; do sleep 30; done; sleep 5
$PY -c "import torch; a=torch.load('rl/runs/diag_critic8x/final.pt',map_location='cpu',weights_only=False); b=torch.load('$C',map_location='cpu',weights_only=False); print('A1 critic fit: update', a['update'], '| policy identical to the clone:', all(torch.equal(a['model'][k], b['model'][k]) for k in b['model']))"
$PY -m rl.diag_signal --ckpt rl/runs/diag_critic8x/final.pt --episodes 640 --out $O/signal.json > $O/signal.stdout 2>&1; echo "A1 rc=$? $(date +%T)"
COMMON="--workers 4 --envs-per-worker 37 --total-steps 11366400 --anneal-lr 0 --lr 1e-4 --val-seeds 0 --ckpt-every-min 999 --init-ckpt $C --kl-ckpt $C --kl-coef 0.1 --ent-coef 0.01 --separate-critic 1 --critic-warmup-updates 60"
$PY -m rl.ppo --run-dir rl/runs/a2_ctl $COMMON > $O/a2_ctl.stdout 2>&1 &
$PY -m rl.ppo --run-dir rl/runs/a2_noshape $COMMON --w-depth 0 --w-earn 0 > $O/a2_noshape.stdout 2>&1 &
$PY -m rl.ppo --run-dir rl/runs/a2_lam995 $COMMON --gae-lambda 0.995 > $O/a2_lam995.stdout 2>&1 &
wait; echo "A2 training done $(date +%T)"
for a in ctl noshape lam995; do cp rl/runs/a2_$a/train.jsonl $O/a2_${a}_train.jsonl; done
echo "chain done $(date '+%F %T')"
