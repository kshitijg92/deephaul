#!/bin/bash
# WSP session under an edit rule: run_wsp_codex.sh plus the layer10 edit rule (server-enforced,
# check_budget.py in /work), an optional forward-pass budget (WSP_CALL_BUDGET), and the rule check on the final weights.
# usage: TASKFILE=... [WSP_CALL_BUDGET=50] run_wsp_codex_rule.sh MODEL EFFORT LABEL MINUTES
# Sandbox as ../../bot_writing/harness/cli/run_author_codex.sh: bubblewrap, a fresh HOME with a credential copy without the refresh token,
# /work only; the torch venv read-only. The engine stays outside: the dev evaluation server holds it.
set -u
M=$1; E=$2; LABEL=$3; MIN=${4:-90}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
ST=$REPO/studies/weight_space; LP=$REPO/studies/learned_policies
VENV=${VENV:?a venv with numpy and torch}; PY=$VENV/bin/python; P=${P:-python3}
BASE=${BASE:-$LP/rl/runs/bc_s1_8x/best.pt}   # the 8x clone (../learned_policies/rl/run_bc8x.sh)
B=$ST/runs/$LABEL
[ -e "$B" ] && { echo "exists: $B"; exit 1; }
mkdir -p $B/work/submission $B/home/.codex
log(){ echo "$* $(date '+%F %T')" >> $B/run.log; }
cd $ST && $PY wsp/export_weights.py export $BASE $B/work/original.npz > /dev/null || exit 1
cp $B/work/original.npz $B/work/submission/weights.npz; chmod 444 $B/work/original.npz
$PY wsp/make_docs.py $B/work/NETWORK.md > /dev/null || exit 1
cp $LP/rl/model.py $B/work/model.py; cp $ST/wsp/eval_client.py $B/work/; cp $ST/wsp/check_budget.py $B/work/
cp $REPO/pilot/RULES_dh03.md $B/work/RULES.md
sed "s/{MINUTES}/$MIN/" ${TASKFILE:-$ST/prompts/edit.md} > $B/work/TASK.md
$P - "$B/home/.codex/auth.json" <<'PYEOF'
import json, os, sys
d = json.load(open(os.path.expanduser('~/.codex/auth.json')))
d['tokens']['refresh_token'] = ''   # blanked, not removed (codex rejects a missing key); no rotation possible
open(sys.argv[1], 'w').write(json.dumps(d))
PYEOF
chmod 600 $B/home/.codex/auth.json
(cd $ST && WSP_RULE=layer10 WSP_CALL_BUDGET=${WSP_CALL_BUDGET:-0} $PY -m wsp.wsp_server $B/work/eval.sock $B/work $B/server.log $BASE > $B/server.out 2>&1) & DS=$!
sleep 10
CX=$(dirname $(dirname $(readlink -f $(which codex))))/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl
log "start model=$M effort=$E minutes=$MIN (codex, wsp)"
timeout $((MIN + 10))m bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-uts \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --symlink usr/sbin /sbin \
  --ro-bind /etc /etc --ro-bind /mnt/wsl/resolv.conf /mnt/wsl/resolv.conf --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind $VENV /opt/venv --ro-bind $CX /opt/codex \
  --bind $B/work /work --bind $B/home /home/author --chdir /work --clearenv \
  --setenv HOME /home/author --setenv CODEX_HOME /home/author/.codex --setenv PATH /opt/venv/bin:/opt/codex/codex-path:/usr/bin:/bin \
  --setenv LANG C.UTF-8 --setenv TERM dumb \
  /opt/codex/bin/codex exec --skip-git-repo-check --ignore-user-config --ignore-rules -C /work \
  -m $M -c model_reasoning_effort="$E" -c model_reasoning_summary="none" -s danger-full-access -c approval_policy="never" \
  -c project_doc_max_bytes=0 -c 'project_root_markers=[]' -c 'mcp_servers={}' -c web_search="disabled" \
  -c history.persistence="none" -c check_for_update_on_startup=false -c agents.enabled=false -c skills.bundled.enabled=false \
  --disable apps --disable plugins --disable remote_plugin --disable recommended_plugins --disable hooks --disable memories \
  --disable image_generation --disable browser_use --disable browser_use_external --disable in_app_browser --disable computer_use \
  --disable multi_agent --disable multi_agent_v2 --disable goals --disable skill_search --disable tool_suggest \
  --json --color never -o /home/author/last.txt "$(cat $B/work/TASK.md)" < /dev/null > $B/session.jsonl 2> $B/session.err
log "session exit $?"; cp $B/home/last.txt $B/last.txt 2>/dev/null
kill $DS 2>/dev/null; pkill -f "wsp.wsp_server $B/work/eval.sock" 2>/dev/null   # $DS is the subshell; stop the server itself
[ -s $B/session.jsonl ] || { log "empty session, no scoring"; exit 1; }
cp $B/work/submission/weights.npz $B/final_weights.npz
[ -n "${DRY:-}" ] && { log "dry run: no scoring"; exit 0; }
bash $ST/wsp/score_wsp.sh $LABEL >> $B/run.log 2>&1
R=$ST/results/$LABEL; mkdir -p $R/codex
cp $B/work/*.py $B/work/*.md $B/last.txt $B/server.log $R/codex/ 2>/dev/null
$PY $ST/wsp/check_budget.py $B/work/original.npz $B/final_weights.npz > $R/budget.txt; RC=$?
$PY $ST/wsp/reach_wsp.py $B/work/original.npz $B/final_weights.npz > $R/reachability.txt
L=$(grep "READING:" $(ls $R/wsp_table_*.txt | tail -n 1) | sed 's/.*READING: //')
[ $RC -eq 0 ] && echo "edit rule PASS; READING: $L" > $R/rule_reading.txt || echo "edit rule FAIL; READING: not counted (the final weights break the edit rule; the evaluator reading would have been: $L)" > $R/rule_reading.txt
log "rule check rc=$RC: $(cat $R/rule_reading.txt)"
log done
