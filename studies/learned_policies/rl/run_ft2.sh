#!/bin/bash
# FT2: PPO from the 4x clone with a pre-trained separate critic, then the evaluations, chained.
# usage: nohup setsid bash studies/learned_policies/rl/run_ft2.sh ENT_COEF > chain.log 2>&1 &   (it ran as run_ft2.sh 0.01)
set -u
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO/studies/learned_policies"
ENT=$1; PY=${PY:-python3}; C=rl/runs/bc_s1_4x/best.pt; O=rl/results/ft2; mkdir -p $O/r1
echo "start $(date '+%F %T') ent_coef $ENT"
$PY -m rl.ppo --run-dir rl/runs/ft2 --workers 12 --envs-per-worker 19 --total-steps 60000000 --wall-min 540 \
  --val-every-min 20 --val-samples 4 --val-at-start 1 --ckpt-every-min 30 --lr 1e-4 --ent-coef $ENT \
  --init-ckpt $C --kl-ckpt $C --kl-coef 0.1 --separate-critic 1 --critic-warmup-updates 60 > $O/train.stdout 2>&1 &
TP=$!
until grep -q '"tag": "init"' rl/runs/ft2/train.jsonl 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 20; done
cp rl/runs/ft2/best.pt $O/init_best_copy.pt
$PY -c "import torch; a=torch.load('$O/init_best_copy.pt',map_location='cpu',weights_only=False); b=torch.load('$C',map_location='cpu',weights_only=False); print('load check: update', a['update'], 'weights identical:', all(torch.equal(a['model'][k], b['model'][k]) for k in b['model']))"
$PY -m rl.evaluate --ckpt $O/init_best_copy.pt --seeds val:0-63 --seed 0 --out $O/load_check_val.jsonl > $O/load_check.stdout 2>&1; echo "load check eval rc=$?"
wait $TP; echo "training done $(date '+%F %T') rc=$?"
$PY -m rl.evaluate --ckpt rl/runs/ft2/best.pt --seeds val:0-63 --seed 0 --samples 8 --out $O/best_val.jsonl > $O/best_val.stdout 2>&1; echo "val best rc=$?"
$PY -m rl.evaluate --ckpt rl/runs/ft2/final.pt --seeds val:0-63 --seed 0 --samples 8 --out $O/final_val.jsonl > $O/final_val.stdout 2>&1; echo "val final rc=$?"
if $PY -c "import torch,sys; sys.exit(0 if torch.load('rl/runs/ft2/best.pt',map_location='cpu',weights_only=False)['update']>0 else 1)"; then
  $PY -m rl.evaluate --ckpt rl/runs/ft2/best.pt --seeds r1 --allow-r1 --seed 0 --samples 8 --out $O/r1/ft2_best.jsonl > $O/r1/ft2_best.stdout 2>&1; echo "r1 best rc=$?"
  $PY -m rl.evaluate --ckpt rl/runs/ft2/final.pt --seeds r1 --allow-r1 --seed 0 --out $O/r1/ft2_final.jsonl > $O/r1/ft2_final.stdout 2>&1; echo "r1 final rc=$?"
else
  echo "r1 skipped: best.pt is the initial clone"
fi
echo "chain done $(date '+%F %T')"
