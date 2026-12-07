"""Compatibility check: feed the new replays to the Watch page's own exporter.

Imports site_brass/watch/tools/export_replays.py (design archive; path in DH_WATCH_EXPORTER), points
its ROOT at watch_r2/scratch/watch_export so nothing is written outside watch_r2/, and calls its export() on every game:
  catalog mode     export(..., supplement=False)  -- what its main() does for site/replays/*.dhz
  supplement mode  export(..., supplement=True)   -- what its main() does for site/highlight_replays/*.json
export() replays the game through the site engine and asserts frame-by-frame agreement, fog rules, and the final
outcome / haul / ticks / calls.  The derived deephaul.watch/1 files are measured, then deleted.
Writes watch_r2/checks/watch_export.json.     usage: python -B tools/watch_export_check.py
"""
import gzip
import importlib.util
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
# The Watch exporter of the brass trial is in the design archive (PLAN decision 15 names the folder); DH_WATCH_EXPORTER
# names another copy.
SRC = Path(__import__("os").environ.get("DH_WATCH_EXPORTER") or Path.home() / "deephaul_archive/ui_directions/site_brass/watch/tools/export_replays.py")
TMP = WORK / "scratch/watch_export"


def main():
    if not SRC.is_file():
        sys.exit(f"Watch exporter not found: {SRC} (set DH_WATCH_EXPORTER to export_replays.py)")
    spec = importlib.util.spec_from_file_location("export_replays", SRC)
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)                       # top level only imports the site engine; main() is not run
    shutil.rmtree(TMP, ignore_errors=True)
    (TMP / "data").mkdir(parents=True)
    X.ROOT = TMP                                     # export() writes ROOT/data/<file>: keep it under watch_r2/
    report = dict(exporter=str(SRC), catalog=[], highlights=[])

    def run(game, seed, ident, raw, source, supplement):
        entry = dict(id=ident, map=None, key=ident, name=game["player"], player=game["player"], file=ident + ".json", seed=str(seed))
        try:
            X.export(game, seed, entry, raw, source, supplement=supplement)
        except AssertionError as e:                  # the message is (id, [[call number, field], ...])
            return dict(ok=False, error=str(e)[:300])
        size = (TMP / "data" / entry["file"]).stat().st_size
        gz = len(gzip.compress((TMP / "data" / entry["file"]).read_bytes(), compresslevel=9, mtime=0))
        return dict(ok=True, bytes=size, gzip_bytes=gz, turns=entry["turns"], outcome=entry["outcome"], haul=entry["haul"])

    for path in sorted((WORK / "replays_r2").glob("*.dhz")):
        raw = path.read_bytes()
        d = json.loads(gzip.decompress(raw))
        for pid, game in d["games"].items():
            ident = f"r2-map{d['map']:02d}-{pid}"
            a = run(game, d["seed"], ident, raw, "replays_r2/" + path.name, False)
            b = run(game, d["seed"], ident, raw, "replays_r2/" + path.name, True)
            report["catalog"].append(dict(id=ident, catalog_mode=a, supplement_mode=b))
    for path in sorted((WORK / "highlight_replays_r2").glob("*.json")):
        if path.name == "index.json":
            continue
        raw = path.read_bytes()
        game = json.loads(raw)
        b = run(game, game["seed"], "hl-" + path.name[:-5], raw, "highlight_replays_r2/" + path.name, True)
        report["highlights"].append(dict(id=path.name, supplement_mode=b))
    cat = report["catalog"]
    report["totals"] = dict(
        catalog_games=len(cat),
        catalog_mode_ok=sum(r["catalog_mode"]["ok"] for r in cat),
        catalog_mode_failed=[r["id"] for r in cat if not r["catalog_mode"]["ok"]],
        supplement_mode_ok=sum(r["supplement_mode"]["ok"] for r in cat),
        highlight_games=len(report["highlights"]),
        highlight_ok=sum(r["supplement_mode"]["ok"] for r in report["highlights"]),
        derived_watch_bytes=sum(r["supplement_mode"].get("bytes", 0) for r in cat),
        derived_watch_gzip_bytes=sum(r["supplement_mode"].get("gzip_bytes", 0) for r in cat),
        derived_watch_bytes_highlights=sum(r["supplement_mode"].get("bytes", 0) for r in report["highlights"]))
    shutil.rmtree(TMP, ignore_errors=True)
    (WORK / "checks").mkdir(exist_ok=True)
    (WORK / "checks/watch_export.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["totals"], indent=1))
    for r in cat:
        if not r["catalog_mode"]["ok"]:
            print("catalog-mode assertion:", r["catalog_mode"]["error"][:160])


if __name__ == "__main__":
    main()
