#!/bin/bash
# Controller-authoring session: one isolated Codex exec session writes a bot.
# usage: run_author_codex.sh MODEL EFFORT LABEL MINUTES [PREV_LABEL]   (PREV_LABEL: continue from that session's bot and summary)
# Sandbox: bubblewrap with only /usr, /etc (ro), the CLI binary, the venv (ro), a fresh HOME holding a
# credential copy WITHOUT the refresh token (no token rotation is possible), and /work. The repo is not mounted.
# The game engine stays outside: the author reaches dev seeds 9500-9599 through a unix-socket dev server.
set -u
M=$1; E=$2; LABEL=$3; MIN=${4:-60}; PREV=${5:-}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)  # the worktree the sessions ran in
WT=$REPO; P=$REPO/.venv/bin/python
B=$REPO/runs_build/pilot/author/$LABEL
[ -e "$B" ] && { echo "exists: $B"; exit 1; }
mkdir -p $B/work/submission $B/home
log(){ echo "$* $(date +%T)" >> $B/run.log; }
(cd $WT && $P -B -m deephaul build-dh-api --output $B/api) || exit 1
cp -r $B/api/dh_api $B/work/dh_api
cp $WT/docs/RULES.md $WT/docs/API.md $WT/pilot/author/devplay.py $B/work/
sed "s/{MINUTES}/$MIN/" $WT/pilot/author/TASK.md > $B/work/TASK.md
if [ -n "$PREV" ]; then
  PB=$REPO/runs_build/pilot/author/$PREV
  cp -r $PB/final_submission/. $B/work/submission/ && rm -rf $B/work/submission/__pycache__
  $P -c "import json,sys; [print(e.get('result','')) for e in map(json.loads, open(sys.argv[1])) if e.get('type')=='result']" $PB/session.jsonl > $B/work/PREVIOUS.md
  cat $WT/pilot/author/CONTINUE.md >> $B/work/TASK.md
else
  cp $WT/pilot/author/starter_policy.py $B/work/submission/policy.py
fi
mkdir -p $B/home/.codex
$P - "$B/home/.codex/auth.json" <<'EOF'
import json, os, sys
d = json.load(open(os.path.expanduser('~/.codex/auth.json')))
d['tokens']['refresh_token'] = ''   # blanked, not removed (codex rejects a missing key); no rotation possible
open(sys.argv[1], 'w').write(json.dumps(d))
EOF
chmod 600 $B/home/.codex/auth.json
$P $WT/pilot/author/devserver.py $B/work/dev.sock $B/dev.log & DS=$!
sleep 2
CX=$(dirname $(dirname $(readlink -f $(which codex))))/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl
log "start model=$M effort=$E minutes=$MIN (codex)"
timeout $((MIN + 10))m bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-uts \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --symlink usr/sbin /sbin \
  --ro-bind /etc /etc --ro-bind /mnt/wsl/resolv.conf /mnt/wsl/resolv.conf --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind $REPO/.venv /opt/venv --ro-bind $CX /opt/codex \
  --bind $B/work /work --bind $B/home /home/author --chdir /work --clearenv \
  --setenv HOME /home/author --setenv CODEX_HOME /home/author/.codex --setenv PATH /opt/venv/bin:/opt/codex/codex-path:/usr/bin:/bin \
  --setenv LANG C.UTF-8 --setenv TERM dumb \
  /opt/codex/bin/codex exec --skip-git-repo-check --ignore-user-config --ignore-rules -C /work \
  -m $M -c model_reasoning_effort="$E" -s danger-full-access -c approval_policy="never" \
  -c project_doc_max_bytes=0 -c 'project_root_markers=[]' -c 'mcp_servers={}' -c web_search="disabled" \
  -c history.persistence="none" -c check_for_update_on_startup=false -c agents.enabled=false -c skills.bundled.enabled=false \
  --disable apps --disable plugins --disable remote_plugin --disable recommended_plugins --disable hooks --disable memories \
  --disable image_generation --disable browser_use --disable browser_use_external --disable in_app_browser --disable computer_use \
  --disable multi_agent --disable multi_agent_v2 --disable goals --disable skill_search --disable tool_suggest \
  --json --color never -o /home/author/last.txt "$(cat $B/work/TASK.md)" < /dev/null > $B/session.jsonl 2> $B/session.err
log "session exit $?"; cp $B/home/last.txt $B/last.txt 2>/dev/null
kill $DS 2>/dev/null
[ -s $B/session.jsonl ] || { log "empty session, no eval"; exit 1; }
cp -r $B/work/submission $B/final_submission
# evaluation: the 4 pilot seeds (step-play comparison) and 16 fresh 64-bit seeds
cd $WT && $P pilot/eval_controller.py $B/final_submission $B/eval $LABEL 9000,9010,9001,9012 fog > $B/eval_pilot.log 2>&1
log "eval pilot exit $?"
$P pilot/eval_controller.py $B/final_submission $REPO/runs_build/pilot/R1 $LABEL random:16:R1 fog > $B/eval_random.log 2>&1
log "eval random exit $?"
log done
