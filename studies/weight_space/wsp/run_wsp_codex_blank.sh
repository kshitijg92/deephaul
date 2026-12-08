#!/bin/bash
# WSP blank arm: one isolated Codex exec session programs an UNTRAINED network of the clone's architecture, then the
# scoring (score_wsp_blank.sh). As run_wsp_codex.sh, except: BASE is the untrained init, CPU only, the task is
# prompts/blank.md (its template had the untrained network's null-test sentence filled in), and NETWORK.md describes an
# untrained network.
# usage: NULLTEXT=... NULLDOC=... run_wsp_codex_blank.sh MODEL EFFORT LABEL MINUTES
# Sandbox as ../../bot_writing/harness/cli/run_author_codex.sh: bubblewrap, a fresh HOME with a credential copy without the refresh token,
# /work only; the torch venv read-only. The engine stays outside: the dev evaluation server holds it.
set -u
NULLTEXT="${NULLTEXT:?}"; NULLDOC="${NULLDOC:?}"
M=$1; E=$2; LABEL=$3; MIN=${4:-90}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
ST=$REPO/studies/weight_space; LP=$REPO/studies/learned_policies
VENV=${VENV:?a venv with numpy and torch}; PY=$VENV/bin/python; P=${P:-python3}
BASE=${BASE:-$LP/rl/runs/wsp_blank_init/init.pt}   # made by wsp/make_blank.py CLONE_CKPT OUT_CKPT 0
export CUDA_VISIBLE_DEVICES=
B=$ST/runs/$LABEL
[ -e "$B" ] && { echo "exists: $B"; exit 1; }
mkdir -p $B/work/submission $B/home/.codex
log(){ echo "$* $(date '+%F %T')" >> $B/run.log; }
cd $ST && $PY wsp/export_weights.py export $BASE $B/work/original.npz > /dev/null || exit 1
cp $B/work/original.npz $B/work/submission/weights.npz; chmod 444 $B/work/original.npz
$PY wsp/make_docs.py $B/work/NETWORK.md > /dev/null || exit 1
sed -i -e "s/^# The network you are editing/# The network you are programming/" -e "s/holds every learned weight of a trained policy network for DeepHaul/holds every weight of an untrained policy network for DeepHaul/" -e "s/It was trained by behaviour cloning on 2,956 games of the designer.s scripted bot\. On sampled play it arrives in about 1 game in 10\./It has PyTorch's default random initialisation and has not been trained. $NULLDOC/" $B/work/NETWORK.md
grep -q -i -E "behaviour cloning|1 game in 10|learned weight" $B/work/NETWORK.md && { echo "NETWORK.md still describes the clone"; exit 1; }
cp $LP/rl/model.py $B/work/model.py; cp $ST/wsp/eval_client.py $B/work/
cp $REPO/pilot/RULES_dh03.md $B/work/RULES.md
sed -e "s/{MINUTES}/$MIN/" -e "s/{NULLTEXT}/$NULLTEXT/" ${TASKFILE:-$ST/prompts/blank.md} > $B/work/TASK.md
grep -q "{" $B/work/TASK.md && { echo "unfilled placeholder in TASK.md"; exit 1; }
$P - "$B/home/.codex/auth.json" <<'PYEOF'
import json, os, sys
d = json.load(open(os.path.expanduser('~/.codex/auth.json')))
d['tokens']['refresh_token'] = ''   # blanked, not removed (codex rejects a missing key); no rotation possible
open(sys.argv[1], 'w').write(json.dumps(d))
PYEOF
chmod 600 $B/home/.codex/auth.json
(cd $ST && $PY -m wsp.wsp_server $B/work/eval.sock $B/work $B/server.log $BASE > $B/server.out 2>&1) & DS=$!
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
bash $ST/wsp/score_wsp_blank.sh $LABEL >> $B/run.log 2>&1
log done
