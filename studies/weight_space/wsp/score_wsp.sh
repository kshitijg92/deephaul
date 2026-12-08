#!/bin/bash
# Scoring of a WSP session: import, audit, validation readout, table, R1 once.
set -u
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
LABEL=$1; ST=$REPO/studies/weight_space; LP=$REPO/studies/learned_policies; PY=${PY:-python3}   # PY needs torch
B=$ST/runs/$LABEL; O=$ST/results/$LABEL; mkdir -p $O/r1
BASE=${BASE:-$LP/rl/runs/bc_s1_8x/best.pt}   # the 8x clone (../learned_policies/rl/run_bc8x.sh)
cd $LP
$PY $ST/wsp/export_weights.py import $BASE $B/final_weights.npz $B/wsp_$LABEL.pt > $O/import.txt 2>&1; echo "import rc=$?"; cat $O/import.txt | cut -c1-400
$PY $ST/wsp/audit_wsp.py $B > $O/audit.txt 2>&1; echo "audit rc=$?"
$PY -m rl.evaluate --ckpt $B/wsp_$LABEL.pt --seeds val:0-63 --seed 0 --samples 8 --out $O/val.jsonl > $O/val.stdout 2>&1; echo "val rc=$?"
$PY $ST/wsp/wsp_table.py $O/val.jsonl $O/import.txt $O/audit.txt > $O/wsp_table_$(date +%Y%m%d_%H%M).txt 2>&1; echo "table rc=$?"
mkdir -p rl/runs/wsp_$LABEL && cp $B/wsp_$LABEL.pt rl/runs/wsp_$LABEL/best.pt && echo '{"type": "none"}' > rl/runs/wsp_$LABEL/train.jsonl
$PY -m rl.evaluate --ckpt $B/wsp_$LABEL.pt --seeds r1 --allow-r1 --seed 0 --samples 8 --out $O/r1/wsp_${LABEL}_best.jsonl > $O/r1/eval.stdout 2>&1; echo "r1 rc=$?"
$PY rl/r1_table.py $O/r1 --runs wsp_$LABEL > $O/r1/r1_table_$(date +%Y%m%d_%H%M).txt 2>&1; echo "r1_table rc=$?"
