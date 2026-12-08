#!/bin/bash
# Controller-authoring session: one isolated Claude CLI session writes a bot.
# FULL-TIME variant: when the model replies before the time is up, the same session is resumed with a time-only nudge
# (no coaching; the task text is unchanged), at most 12 times, until 4 minutes remain. The loop stops on a failed or very short
# part. Sessions persist only inside the sandbox HOME ($B/home).
# env: NUDGES=N (max nudges, default 12; 0 = none), CLOCK=1 (state the absolute deadline and that `date` works),
#      CLOCKTOOL=1 (advertise an MCP clock tool, mcp__clock__curr_time, like Codex's built-in one; task text unchanged)
# usage: run_author_full.sh MODEL EFFORT LABEL MINUTES [PREV_LABEL]   (PREV_LABEL: continue from that session's bot and summary)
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
SID=$($P -c "import uuid; print(uuid.uuid4())")
DEADLINE=$(( $(date +%s) + MIN * 60 ))
MAXN=${NUDGES:-12}   # NUDGES=0: a single session, no nudges
if [ "${CLOCK:-0}" = 1 ]; then   # CLOCK=1: tell the author its absolute deadline and that the clock works
  printf '\nClock: your work time ends at %s (sandbox clock; run `date` to see the current time).\n' "$(date -d @$DEADLINE +%H:%M)" >> $B/work/TASK.md
fi
MCPCFG='{"mcpServers":{}}'; TOOLBIND=""; ALLOWED="Bash Read Write Edit Glob Grep"
if [ "${CLOCKTOOL:-0}" = 1 ]; then   # the server file is mounted read-only outside /work
  MCPCFG='{"mcpServers":{"clock":{"command":"/opt/venv/bin/python","args":["/opt/clock/clock_mcp.py"]}}}'
  TOOLBIND="--ro-bind $WT/pilot/author/clock_mcp.py /opt/clock/clock_mcp.py"; ALLOWED="$ALLOWED mcp__clock__curr_time"
fi
log "start model=$M effort=$E minutes=$MIN nudges<=$MAXN clock=${CLOCK:-0} clocktool=${CLOCKTOOL:-0} sid=$SID"
run(){  # $1: prompt, $2: session flag (--session-id or --resume)
  T=$(( (DEADLINE - $(date +%s)) / 60 + 10 ))
  timeout ${T}m bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-uts \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --symlink usr/sbin /sbin \
  --ro-bind /etc /etc --ro-bind /mnt/wsl/resolv.conf /mnt/wsl/resolv.conf --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind $REPO/.venv /opt/venv --ro-bind $CLI /opt/claude/claude $TOOLBIND \
  --bind $B/work /work --bind $B/home /home/author --chdir /work --clearenv \
  --setenv HOME /home/author --setenv CLAUDE_CONFIG_DIR /home/author/.claude --setenv PATH /opt/venv/bin:/usr/bin:/bin \
  --setenv LANG C.UTF-8 --setenv TERM dumb --setenv DISABLE_AUTOUPDATER 1 --setenv CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC 1 \
  --setenv DISABLE_TELEMETRY 1 --setenv ENABLE_CLAUDEAI_MCP_SERVERS false --setenv CLAUDE_CODE_DISABLE_AUTO_MEMORY 1 \
  --setenv CLAUDE_CODE_DISABLE_CLAUDE_MDS 1 --setenv CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS 1 --setenv CLAUDE_CODE_DISABLE_ORG_MEMORY 1 \
  /opt/claude/claude -p "$1" $2 $SID --model $M --effort $E \
  --tools "Bash,Read,Write,Edit,Glob,Grep" --permission-mode bypassPermissions --allowedTools "$ALLOWED" \
  --setting-sources "" --strict-mcp-config --mcp-config "$MCPCFG" --disable-slash-commands \
  --settings '{"disableAllHooks":true,"autoMemoryEnabled":false}' \
  --max-turns 300 --output-format stream-json --verbose < /dev/null >> $B/session.jsonl 2>> $B/session.err
  RC=$?; log "session part exit $RC"; return $RC
}
run "$(cat $B/work/TASK.md)" --session-id || { log "first part failed; no nudges"; NOFAIL=0; }
N=0; NOFAIL=${NOFAIL:-1}
while [ $NOFAIL = 1 ] && [ $(( DEADLINE - $(date +%s) )) -gt 240 ] && [ $N -lt $MAXN ]; do
  N=$((N + 1)); R=$(( (DEADLINE - $(date +%s)) / 60 ))
  log "nudge $N ($R min left)"
  T0=$(date +%s)
  run "Time check: about $R of your $MIN minutes of work time remain. The task is unchanged; keep working on it. Reply with your summary only when less than 5 minutes remain." --resume \
    || { log "nudge part failed; stopping"; break; }
  [ $(( $(date +%s) - T0 )) -lt 30 ] && { log "nudge part under 30 s; stopping"; break; }
done
log "session done nudges=$N"
kill $DS 2>/dev/null
[ -s $B/session.jsonl ] || { log "empty session, no eval"; exit 1; }
cp -r $B/work/submission $B/final_submission
# evaluation: the 4 pilot seeds (step-play comparison) and 16 fresh 64-bit seeds
cd $WT && $P pilot/eval_controller.py $B/final_submission $B/eval $LABEL 9000,9010,9001,9012 fog > $B/eval_pilot.log 2>&1
log "eval pilot exit $?"
$P pilot/eval_controller.py $B/final_submission $REPO/runs_build/pilot/R1 $LABEL random:16:R1 fog > $B/eval_random.log 2>&1
log "eval random exit $?"
log done
