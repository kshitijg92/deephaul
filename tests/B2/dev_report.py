"""B2 dev report (informational; tuning is phase 0): python tests/B2/dev_report.py

1. Mean Haul, arrival rate and outcome counts per representative configuration (B2-01) on
   dev seeds 0-31, both variants (in-process engine loop, enriched observations).
2. The same configurations on dev seeds 0-7, both variants, through the real S1 server with
   tools/replay.py validation, joined to the in-process rows (they must be identical).
Results go to tests/B2/fixtures/dev_report.json. At most 4 worker processes.
"""
from collections import Counter
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import b2_support as S  # noqa: E402

KEYS = ("outcome", "haul", "ticks", "calls")


def main():
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        api = S.build_api(Path(tmp) / "api")
        with S.expert_modules(api) as expert:
            configs = {f: S.config_by_name(expert, f) for f in S.FAMILIES}
            shas = {f: expert.config_sha256(c) for f, c in configs.items()}
        t = time.time()
        rows = S.inprocess_sweep(api, list(configs.values()), range(32), ("fog", "full"))
        local = {(r["config_sha256"], r["seed"], r["variant"]): r for r in rows}
        table = {}
        for f, sha in shas.items():
            table[f] = {"config_sha256": sha}
            for v in ("fog", "full"):
                sel = [r for r in rows if r["config_sha256"] == sha and r["variant"] == v]
                oc = Counter(r["outcome"] for r in sel)
                table[f][v] = dict(mean_haul=round(sum(r["haul"] for r in sel) / len(sel), 1),
                                   total_haul=sum(r["haul"] for r in sel), arrived=oc["arrived"],
                                   episodes=len(sel), outcomes=dict(sorted(oc.items())),
                                   bad=sum(r["bad"] for r in sel), repeats=sum(r["repeats"] for r in sel),
                                   max_cpu_per_act_s=max(r["cpu_max"] for r in sel))
                print(f"{f:22s} {v:4s} mean={table[f][v]['mean_haul']:8.1f} arrived={oc['arrived']:2d}/32 "
                      f"{dict(sorted(oc.items()))}", flush=True)
        report["haul_dev_0_31"] = table
        report["haul_wall_s"] = round(time.time() - t)
        S.save_fixture("dev_report.json", report)
        t = time.time()
        results = S.server_sweep(Path(tmp), api, list(configs.values()), range(8), ("fog", "full"))
        mismatches = [r for r in results if tuple(r[k] for k in KEYS) != tuple(
            local[(r["config_sha256"], r["seed"], r["variant"])][k] for k in KEYS)]
        report["server_dev_0_7"] = dict(
            episodes=len(results), valid_final=sum(r["replay"] == "valid_final" for r in results),
            completed=sum(r["outcome"] != "running" for r in results),
            bad_actions=sum(r["bad"] for r in results), zero_progress_repeats=sum(r["repeats"] for r in results),
            max_cpu_per_act_s=max(r["cpu_max"] for r in results), inprocess_mismatches=len(mismatches),
            wall_s=round(time.time() - t))
        print(report["server_dev_0_7"], flush=True)
    S.save_fixture("dev_report.json", report)


if __name__ == "__main__":
    main()
