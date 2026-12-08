"""Score AI-written DeepHaul bots the same way: (a) as the authoring pilot did, (b) on the current benchmark.

usage: score_bots.py [--out DIR] [--workers N] [--only MODES] [--force] [--include-invalid] SESSION_DIR [SESSION_DIR ...]

SESSION_DIR is an authoring session folder (runs_build/pilot/author/<label>, or one written by
../harness/api/run_author_api.py). Only <session>/final_submission (the bot), <session>/api/dh_api (the public package
the author saw) and status.json are opened; session logs are never read here.

Where model-written code runs. A bot is model-written code, so nothing here touches it on the host:
  1. staging   <session>/final_submission and <session>/api/dh_api are copied to <out>/staged/<label>/ with
               ../harness/api/safe_fs.py: regular files only, nothing followed (a link, FIFO, socket or device is
               skipped and listed in stage.json), at most 50 MB and 2,000 files. A session without a regular
               policy.py is skipped.
  2. the jail  every scorer process runs inside ../harness/api/jail.py's ScoreJail: no network, no home directory, no
               credentials, empty environment, the worktree and the staged bot read-only, a 2 GiB tmpfs /tmp, 512 MB
               per file, and <out>/<mode>/<label> as the only writable folder. Inside it the scorer starts the
               project's own bot sandbox (PolicySandbox) as it always did, so the bot is two jails deep.
The scripted bot (ref_bot) is the project's own code, not model-written; its usual commands run unchanged.

Modes (comma list for --only; default: all):
  a_pilot     the ORIGINAL scorer, unchanged (pilot worktree, pilot/eval_controller.py): seeds 9000,9010,9001,9012, fog
  a_r1        the ORIGINAL scorer, unchanged: random:16:R1, fog (the 16 "fresh seeds" of the pilot tables)
  bridge_r1   this folder's play_bot.py on the dh-0.3 worktree's engine with rules dh-0.2.1, R1: must equal a_r1
  b_r2        current benchmark: dh-0.3, the 16 Round 2 maps, fog, Haul mode; adapter "legacy" (play_bot.py)
  b_r2_rep2   b_r2 again (is the bot deterministic?)
  b_r2_native cross-check with the other adapter (dh-0.3 wire format and dh-0.3's dh_api)
  b_oldapi    dh-0.3 wire format with the session's own dh_api, first 2 Round 2 maps (shows why an adapter is needed)
  b_none      no adapter, first Round 2 map (shows the runner's own refusal)
  ref_bot     the scripted bot: pilot/eval_bot.py on the pilot seeds and R1 (pilot worktree) and
              pilot/run_pilot.py expert acceptance --rules dh-0.3 on Round 2 (dh-0.3 worktree), both unchanged

Paths (environment overrides): DH_PILOT_WT (default the repo root, else /pilotwt),
DH_DH03_WT (the repo root), DH_RUNS (<repo>/runs_build/pilot).
Everything is written under --out (default: ./out next to this file).
Round 2 seeds are read from DH_RUNS/R2/seeds.txt and given to the scorer as arguments; the UB is read from
the dh-0.3 worktree (pilot/ub_r2.json). Neither is copied into a session folder or into anything a bot can read.
The study's recheck.py computes the tables from the summary rows.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness" / "api"))
import jail as J                # noqa: E402
import safe_fs as S             # noqa: E402
from jail import ScoreJail      # noqa: E402

_REPO = next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file())
VENV = os.environ.get("DH_VENV") or str(_REPO / ".venv")
PY = os.environ.get("DH_PYTHON") or VENV + "/bin/python"
JPY = "/opt/venv/bin/python"        # the same interpreter, as the scoring jail sees it
COPY_BYTES, COPY_FILES = 50 << 20, 2000
JOB_TIMEOUT_S = 3 * 3600


def first_dir(*cands):
    for c in cands:
        if c and Path(c).is_dir():
            return Path(c)
    raise SystemExit(f"none of these exist: {cands}")


PILOT_WT = first_dir(os.environ.get("DH_PILOT_WT"), str(_REPO), "/pilotwt")
DH03_WT = first_dir(os.environ.get("DH_DH03_WT"), str(_REPO))
RUNS = first_dir(os.environ.get("DH_RUNS"), str(_REPO / "runs_build" / "pilot"))
PILOT_SEEDS = "9000,9010,9001,9012"     # run_author_full.sh, in this order
R1_SPEC = "random:16:R1"
ALL = ["a_pilot", "a_r1", "bridge_r1", "b_r2", "b_r2_rep2", "b_r2_native", "b_oldapi", "b_none", "ref_bot"]


def r2_seeds():
    return [int(x) for x in (RUNS / "R2" / "seeds.txt").read_text().split()]


def rows(path):
    return [json.loads(l) for l in open(path) if l.strip().startswith("{")] if Path(path).exists() else []


def stage(label, sess, out):
    """Copy the bot and the dh_api package it was written against out of the session folder: regular files only,
    nothing followed, capped. Returns the report (also written to <out>/staged/<label>/stage.json)."""
    d = out / "staged" / label
    if os.path.lexists(d):
        shutil.rmtree(d)        # rmtree does not follow links, and this folder holds regular files only
    d.mkdir(parents=True)
    sub = S.safe_copy_tree(sess / "final_submission", d / "submission", max_bytes=COPY_BYTES, max_files=COPY_FILES)
    api = S.safe_copy_tree(sess / "api" / "dh_api", d / "dh_api", max_bytes=COPY_BYTES, max_files=COPY_FILES, first=())
    policy = S.read_regular(d / "submission" / "policy.py", COPY_BYTES)
    rep = dict(label=label, session=str(sess), has_policy=policy is not None,
               policy_sha256=hashlib.sha256(policy).hexdigest() if policy is not None else None,
               submission={k: sub[k] for k in ("source", "files", "bytes", "n_skipped", "skipped", "over_cap")},
               dh_api={k: api[k] for k in ("source", "files", "bytes", "n_skipped", "skipped", "over_cap")})
    (d / "stage.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def job(mode, label, out):
    """(expected rows, worktree, argv inside the jail) for one bot in one mode. In the jail the worktree is /opt/wt,
    the staged bot /in/submission, the staged dh_api /in/dh_api, this folder's play_bot.py /opt/score/play_bot.py
    and the output folder /out."""
    play = [JPY, "-B", "/opt/score/play_bot.py", "/in/submission", "/out", label, "--root", "/opt/wt"]
    ub = ["--ub", "/opt/wt/pilot/ub_r2.json"]
    r2 = r2_seeds()
    r2_all = ",".join(map(str, r2))
    if mode == "a_pilot":
        return 4, PILOT_WT, [JPY, "-B", "pilot/eval_controller.py", "/in/submission", "/out", label, PILOT_SEEDS, "fog"]
    if mode == "a_r1":
        return 16, PILOT_WT, [JPY, "-B", "pilot/eval_controller.py", "/in/submission", "/out", label, R1_SPEC, "fog"]
    if mode == "bridge_r1":
        return 16, DH03_WT, play + ["--rules", "dh-0.2.1", "--seeds", R1_SPEC, "--api", "/in/dh_api", "--no-calls"]
    if mode == "b_r2":
        return 16, DH03_WT, play + ["--rules", "dh-0.3", "--seeds", r2_all, "--api", "/in/dh_api", "--adapter", "legacy"] + ub
    if mode == "b_r2_rep2":
        return 16, DH03_WT, play + ["--rules", "dh-0.3", "--seeds", r2_all, "--api", "/in/dh_api", "--adapter", "legacy", "--no-calls"] + ub
    if mode == "b_r2_native":
        return 16, DH03_WT, play + ["--rules", "dh-0.3", "--seeds", r2_all, "--api", "root", "--adapter", "native", "--no-calls"] + ub
    if mode == "b_oldapi":
        return 2, DH03_WT, play + ["--rules", "dh-0.3", "--seeds", ",".join(map(str, r2[:2])), "--api", "/in/dh_api",
                                   "--adapter", "native", "--no-calls"] + ub
    if mode == "b_none":
        return 1, DH03_WT, play + ["--rules", "dh-0.3", "--seeds", str(r2[0]), "--api", "/in/dh_api", "--adapter", "none", "--no-calls"] + ub
    raise ValueError(mode)


def run(mode, label, n, worktree, argv, out, force):
    d = out / mode / label
    if d.exists() and not force and (len(rows(d / "summary.jsonl")) >= n or (mode == "b_none" and (d / "log.txt").exists())):
        return mode, label, "kept", 0.0
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    st = out / "staged" / label
    jail = ScoreJail(worktree, VENV, st / "submission", d,
                     ro=[(st / "dh_api", "/in/dh_api"), (HERE / "play_bot.py", "/opt/score/play_bot.py")])
    r = jail.run(argv, timeout=JOB_TIMEOUT_S, log_path=d / "log.txt")
    (d / "jail.json").write_text(json.dumps(dict(argv=jail.argv(["SCORER"]), **r), indent=1) + "\n")
    got = len(rows(d / "summary.jsonl"))
    ok = r["exit_code"] == 0 and got == n
    return mode, label, "ok" if ok else f"FAILED rc={r['exit_code']} rows={got}/{n}" + (" timeout" if r["timed_out"] else ""), r["dt_s"]


def ref_bot(out, force):
    """The scripted bot through the two original entry points (deterministic; one game per map). It is the project's
    own code, not model-written: its usual commands run as they are, with a clean environment."""
    res = []
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    env = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", TMPDIR=str(out / "tmp"), PYTHONDONTWRITEBYTECODE="1")
    for name, spec, n in (("pilot", PILOT_SEEDS, 8), ("r1", R1_SPEC, 32)):      # eval_bot plays scan-on and scan-off
        d = out / "ref_bot" / f"a_{name}"
        if d.exists() and not force and len(rows(d / "summary.jsonl")) >= n:
            res.append(("ref_bot", f"a_{name}", "kept", 0.0)); continue
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        t = time.time()
        with open(d / "log.txt", "w") as log:
            rc = subprocess.run([PY, "-B", "pilot/eval_bot.py", str(d), spec, "fog"], cwd=PILOT_WT, env=env,
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        res.append(("ref_bot", f"a_{name}", "ok" if rc == 0 and len(rows(d / "summary.jsonl")) == n else f"FAILED rc={rc}", time.time() - t))
    d = out / "ref_bot" / "b_r2"
    if d.exists() and not force and len(rows(d / "summary.jsonl")) >= 16:
        res.append(("ref_bot", "b_r2", "kept", 0.0))
    else:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        t = time.time()
        rc = 0
        with open(d / "log.txt", "w") as log:
            for seed in r2_seeds():     # the command that played the leaderboard's scripted-bot games
                rc |= subprocess.run([PY, "-B", "pilot/run_pilot.py", "expert", "acceptance", str(seed), "fog", str(d),
                                      "--rules", "dh-0.3"], cwd=DH03_WT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL).returncode
        res.append(("ref_bot", "b_r2", "ok" if rc == 0 and len(rows(d / "summary.jsonl")) == 16 else f"FAILED rc={rc}", time.time() - t))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default=",".join(ALL))
    ap.add_argument("--force", action="store_true", help="redo modes that already have their rows")
    ap.add_argument("--include-invalid", action="store_true", help="also score sessions whose status.json says valid=false")
    a = ap.parse_args()
    # no core dump of this process or of any scorer or bot it starts: on WSL a dump is written to the Windows drive,
    # outside every cap (../harness/api/jail.py, "Core dumps"); the scoring jail keeps the limit from being changed
    core = J.no_core_dumps()
    if not core["ok"]:
        raise SystemExit(J.NO_CORE_TEXT)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    modes = [m for m in a.only.split(",") if m]
    bad = [m for m in modes if m not in ALL]
    if bad:
        raise SystemExit(f"unknown modes {bad}; choose from {ALL}")

    sessions, skipped = [], []
    for s in a.sessions:
        sess = Path(s).resolve()
        label = sess.name
        raw = S.read_regular(sess / "status.json", 16 << 20)
        status = json.loads(raw) if raw is not None else None
        if status is not None and not status.get("valid", False) and not a.include_invalid:
            skipped.append((label, f"marked invalid: {status.get('invalid_reason')}"))
            continue
        st = stage(label, sess, out)
        if not st["has_policy"]:
            skipped.append((label, "no regular file final_submission/policy.py (session unfinished or failed, or the bot "
                                   f"was not a regular file: source {st['submission']['source']}, {st['submission']['n_skipped']} skipped)"))
        elif st["dh_api"]["files"] == 0:
            skipped.append((label, "no api/dh_api"))
        else:
            sessions.append((label, sess))
            note = "".join(f"; {k}: {st[k]['n_skipped']} entries not copied" + (" (over the cap)" if st[k]["over_cap"] else "")
                           for k in ("submission", "dh_api") if st[k]["n_skipped"] or st[k]["over_cap"])
            print(f"staged       {label:28s} {st['submission']['files']} files, {st['submission']['bytes']} bytes{note}", flush=True)
    labels = [l for l, _ in sessions]
    if len(set(labels)) != len(labels):
        raise SystemExit("two session folders share a name")
    for label, why in skipped:
        print(f"SKIP {label}: {why}", flush=True)

    known = json.loads((out / "sessions.json").read_text()) if (out / "sessions.json").exists() else {}
    known.update({label: str(sess) for label, sess in sessions})
    (out / "sessions.json").write_text(json.dumps(known, indent=1) + "\n")
    (out / "paths.json").write_text(json.dumps(dict(pilot_wt=str(PILOT_WT), dh03_wt=str(DH03_WT), runs=str(RUNS)), indent=1) + "\n")

    jobs = [(m, label, *job(m, label, out)) for m in modes if m != "ref_bot" for label, sess in sessions]
    t0 = time.time()
    failed = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run, m, label, n, wt, argv, out, a.force) for m, label, n, wt, argv in jobs]
        if "ref_bot" in modes:
            futs.append(ex.submit(ref_bot, out, a.force))
        for f in futs:
            r = f.result()
            for mode, label, state, dt in (r if isinstance(r, list) else [r]):
                # b_none is expected to fail: the runner refuses a dh-0.3 game (that refusal is the result)
                if state.startswith("FAILED") and mode == "b_none":
                    state = "refused by the runner, as expected (no adapter) " + state[len("FAILED"):].strip()
                elif state.startswith("FAILED"):
                    failed += 1
                print(f"{mode:12s} {label:28s} {state} ({dt:.0f}s)", flush=True)
    shutil.rmtree(out / "tmp", ignore_errors=True)
    print(f"done in {time.time() - t0:.0f}s; {failed} failed job(s); outputs in {out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
