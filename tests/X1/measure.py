"""Reproduce the two measurement runs: python -m tests.X1.measure OUTPUT_DIR."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from deephaul.core.constants import profile
from deephaul.core.hashing import canon, state_hash
from deephaul.testing.fixtures import tiny_world_cases, tiny_world_spares
from deephaul.tools.exact_tiny import evidence_run, solve
from deephaul.tools.upper_bound import bound_inputs, market_bound
from tests.X1.proposal import DATA, descriptors, openings

ARCHIVE = "wave3-evidence.zip"
INDEX = "measurements.csv"


def member(run, address):
    return f"runs/{run}/evidence/x1/{address}.json"


def archive_bytes(archive, name, raw):
    archive.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)


def measure(destination):
    destination.mkdir(parents=True, exist_ok=True)
    groups = [("registered", tiny_world_cases() + tiny_world_spares()), ("proposed", openings())]
    rows = []
    with TemporaryDirectory(dir=destination) as scratch:
        root = Path(scratch)
        with ZipFile(root / ARCHIVE, "w") as archive:
            cases = dict(cases=list(descriptors()), spares=json.loads((DATA / "tiny_cases.json").read_bytes())["spares"])
            archive_bytes(archive, "proposed_tiny_cases.json", canon(cases))
            for group, suite in groups:
                run = "x1-" + group
                hashes = {name: state_hash(s) for name, s in suite}
                with evidence_run(root / "runs" / run, fixtures=hashes):
                    for name, opening in suite:
                        report = solve(opening)
                        exact_sha = sha256(canon(report)).hexdigest()
                        for address in (exact_sha, report["labels_sha"]):
                            if address is not None:
                                path = member(run, address)
                                raw = (root / path).read_bytes()
                                assert sha256(raw).hexdigest() == address
                                archive_bytes(archive, path, raw)
                        inp = bound_inputs(opening)
                        bound = market_bound(profile(opening.config.profile), inp["ore_counts"],
                                             inp["prices"], start=inp["start"])
                        rows.append(dict(group=group, fixture=name, initial_state_hash=hashes[name],
                                         exact_sha=exact_sha, **{k: report[k] for k in (
                                             "status", "optimum", "cap_reason", "cpu_s", "unique_labels",
                                             "expanded_labels", "successor_count", "labels_sha")}, ub_market=bound))
                        print(group, name, report["status"], f"{report['cpu_s']:.3f}", flush=True)
        with (root / INDEX).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        for name in (ARCHIVE, INDEX):
            (root / name).replace(destination / name)


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
