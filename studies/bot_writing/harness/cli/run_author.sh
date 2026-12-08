#!/bin/bash
# Controller-authoring session: one isolated Claude CLI session writes a bot.
# usage: run_author.sh MODEL EFFORT LABEL MINUTES [PREV_LABEL]   (PREV_LABEL: continue from that session's bot and summary)
# Sandbox: bubblewrap with only /usr, /etc (ro), the CLI binary, the venv (ro), a fresh HOME holding a
# credential copy WITHOUT the refresh token (no token rotation is possible), and /work. The repo is not mounted.
# The game engine stays outside: the author reaches dev seeds 9500-9599 through a unix-socket dev server.
set -u
M=$1; E=$2; LABEL=$3; MIN=${4:-60}; PREV=${5:-}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)  # the worktree the sessions ran in
WT=$REPO; P=$REPO/.venv/bin/python
B=$REPO/runs_build/pilot/author/$LABEL
[ -e "$B" ] && { echo "exists: $B"; exit 1; }
mkdir -p $B/work/submission $B/home/.claude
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
$P - "$B/home/.claude/.credentials.json" <<'EOF'
import json, os, sys
d = json.load(open(os.path.expanduser('~/.claude/.credentials.json')))
d['claudeAiOauth'].pop('refreshToken', None)
open(sys.argv[1], 'w').write(json.dumps(d))
EOF
chmod 600 $B/home/.claude/.credentials.json
$P $WT/pilot/author/devserver.py $B/work/dev.sock $B/dev.log & DS=$!
sleep 2
CLI=$(readlink -f $(which claude))
log "start model=$M effort=$E minutes=$MIN"
timeout $((MIN + 10))m bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-uts \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --symlink usr/sbin /sbin \
  --ro-bind /etc /etc --ro-bind /mnt/wsl/resolv.conf /mnt/wsl/resolv.conf --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind $REPO/.venv /opt/venv --ro-bind $CLI /opt/claude/claude \
  --bind $B/work /work --bind $B/home /home/author --chdir /work --clearenv \
  --setenv HOME /home/author --setenv CLAUDE_CONFIG_DIR /home/author/.claude --setenv PATH /opt/venv/bin:/usr/bin:/bin \
  --setenv LANG C.UTF-8 --setenv TERM dumb --setenv DISABLE_AUTOUPDATER 1 --setenv CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC 1 \
  --setenv DISABLE_TELEMETRY 1 --setenv ENABLE_CLAUDEAI_MCP_SERVERS false --setenv CLAUDE_CODE_DISABLE_AUTO_MEMORY 1 \
  --setenv CLAUDE_CODE_DISABLE_CLAUDE_MDS 1 --setenv CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS 1 --setenv CLAUDE_CODE_DISABLE_ORG_MEMORY 1 \
  /opt/claude/claude -p "$(cat $B/work/TASK.md)" --model $M --effort $E \
  --tools "Bash,Read,Write,Edit,Glob,Grep" --permission-mode bypassPermissions --allowedTools "Bash Read Write Edit Glob Grep" \
  --setting-sources "" --strict-mcp-config --mcp-config '{"mcpServers":{}}' --disable-slash-commands \
  --settings '{"disableAllHooks":true,"autoMemoryEnabled":false}' --no-session-persistence \
  --max-turns 300 --output-format stream-json --verbose < /dev/null > $B/session.jsonl 2> $B/session.err
log "session exit $?"
kill $DS 2>/dev/null
cp -r $B/work/submission $B/final_submission
# evaluation: the 4 pilot seeds (step-play comparison) and 16 fresh 64-bit seeds
cd $WT && $P pilot/eval_controller.py $B/final_submission $B/eval $LABEL 9000,9010,9001,9012 fog > $B/eval_pilot.log 2>&1
log "eval pilot exit $?"
$P pilot/eval_controller.py $B/final_submission $REPO/runs_build/pilot/R1 $LABEL random:16:R1 fog > $B/eval_random.log 2>&1
log "eval random exit $?"
log done
