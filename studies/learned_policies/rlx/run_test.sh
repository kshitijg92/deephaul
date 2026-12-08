#!/bin/bash
# RLX test: one run per policy on the 512 fresh seeds in $T/work/test_seeds512.txt, then the scripted bot on the same
# contiguous range. Jail: no network, no credentials, read-only repository and venv, GPU, $T/work writable as /work.
# Run under systemd-run with a memory cap.
# T: a folder whose work/ holds test_seeds512.txt; VENV: a venv with numpy and torch. Pass both in.
T=${RLX_TEST_DIR:?set RLX_TEST_DIR (a folder holding work/test_seeds512.txt)}; VENV=${VENV:?set VENV (a venv with torch)}
L=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); RL=$L/studies/learned_policies
A=$(head -1 $T/work/test_seeds512.txt); B=$(tail -1 $T/work/test_seeds512.txt)
echo "start $(date '+%F %T %Z') seeds $A-$B" >> $T/run.log
bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-uts --unshare-net \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --symlink usr/sbin /sbin \
  --ro-bind /etc /etc --proc /proc --dev /dev --dev-bind /dev/dxg /dev/dxg --tmpfs /tmp \
  --ro-bind $VENV /opt/venv --ro-bind $L $L \
  --bind $T/work /work --chdir /work --clearenv \
  --setenv HOME /work --setenv PATH /opt/venv/bin:/usr/bin:/bin --setenv LD_LIBRARY_PATH /usr/lib/wsl/lib \
  --setenv LANG C.UTF-8 --setenv PYTHONDONTWRITEBYTECODE 1 --setenv TZ America/Los_Angeles \
  /bin/bash -c "
    for p in submission bc1 clone; do
      echo \"\$p start \$(date '+%T')\"
      /opt/venv/bin/python -B $RL/rlx/eval_rlx.py --policy \$p --seeds /work/test_seeds512.txt --out /work/test_\$p.jsonl --sample-seed 0 --device cuda > /work/test_\$p.log 2>&1
      echo \"\$p exit \$? \$(date '+%T')\"
    done
    echo \"bot start \$(date '+%T')\"
    cd $RL && /opt/venv/bin/python -B -m rl.demos --seeds $A-$B --out /work/bot_test --workers 8 --no-save > /work/test_bot.log 2>&1
    echo \"bot exit \$? \$(date '+%T')\"
  " >> $T/run.log 2>&1
echo "end $(date '+%F %T %Z')" >> $T/run.log
