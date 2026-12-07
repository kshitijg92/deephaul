#!/bin/bash
# Rebuild and re-check everything.  Writes only under watch_r2/.  No network.
#   bash tools/run_all.sh
# -B: never write __pycache__ into the read-only repo / deploy folder that the engine is imported from.
set -euo pipefail
PY=${DH_PYTHON:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/.venv/bin/python}
cd "$(dirname "$0")/.."
mkdir -p checks scratch
echo "== 1. prove the pipeline on the deployed Round 1 files";  $PY -B tools/prove_r1.py            | tail -1
echo "== 2. Round 2 catalog (144 games, 16 files)";             $PY -B tools/build_r2.py            | tail -1
echo "== 3. highlight-card games";                              $PY -B tools/build_highlights.py    | tail -1
echo "== 4. replay every game through the site's engine";       $PY -B tools/verify.py              | tail -1
echo "== 5. feed the files to the Watch exporter";              $PY -B tools/watch_export_check.py  > scratch/watch_export.log
echo "== 6. leak check";                                        $PY -B tools/leak_check.py          | tail -1
# is this build byte-for-byte the previous one?
sha256sum replays_r2/* highlight_replays_r2/* > checks/outputs.sha256.new
if [ -f checks/outputs.sha256 ]; then
  if cmp -s checks/outputs.sha256 checks/outputs.sha256.new; then
    echo "this build gave the same sha256 as the previous build for all $(wc -l < checks/outputs.sha256.new) output files ($(date '+%Y-%m-%d %H:%M'))." > checks/rerun.txt
  else
    echo "**this build DIFFERS from the previous build** in $(diff checks/outputs.sha256 checks/outputs.sha256.new | grep -c '^>') output files ($(date '+%Y-%m-%d %H:%M'))." > checks/rerun.txt
  fi
  cat checks/rerun.txt
fi
mv checks/outputs.sha256.new checks/outputs.sha256
echo "== 7. CHECKS.md";                                         $PY -B tools/make_checks_md.py
rm -rf scratch
