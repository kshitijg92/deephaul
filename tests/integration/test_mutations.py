import json
from copy import deepcopy

import pytest

from deephaul.core.canon import canon
from deephaul.tools.replay import validate
from v1_batch import Batch, digest, encode, play_random, random_job


def mutate(rows, index):
    hdr, step, *_, tail = rows
    # Every edit is a single, schema-valid field. In particular a state hash
    # can never substitute for the independently regenerated observation hash.
    targets = [(step, "state_hash", hdr["initial_state_hash"]),
               (tail, "haul", tail["haul"] + 1),
               (step["delta"], "credits", step["delta"]["credits"] + 1),
               (hdr, "world_attempt", hdr["world_attempt"] + 1),
               (step, "i", step["i"] + 1),
               (step, "obs_hash", step["state_hash"]),
               (tail["ledger"], "fuel_burned", tail["ledger"]["fuel_burned"] + 1),
               (step, "tick_before", step["tick_before"] + 1)]
    obj, key, value = targets[index % len(targets)]
    assert obj[key] != value
    obj[key] = value


def campaign(tmp_path, random_policy, count):
    for lo in range(0, count, 16):
        # The short registered action horizon keeps the test focused on log
        # authentication. T56 separately uses the normal 400-call Haul budget.
        rows = [random_job(i, call_cap=2 + i % 3, variant="full" if i % 2 else "fog")
                for i in range(lo, min(lo + 16, count))]
        batch = Batch(tmp_path / f"mutation-{lo}", rows)
        play_random(batch, random_policy)
        for index, rel in enumerate(batch.paths, lo):
            path = batch.root / rel
            original = path.read_bytes()
            report = validate(path, batch.seeds, batch.root, **batch.anchors)
            assert report["ok"] and report["status"] == "valid_final" and report["first_divergence"] is None, report
            records = [json.loads(line) for line in original.splitlines()]
            mutate(records, index)
            try:
                for rechain in (False, True):
                    altered, _ = encode(records, rechain=rechain)
                    path.write_bytes(altered)
                    bad = validate(path, batch.seeds, batch.root, **batch.anchors)
                    assert not bad["ok"] and bad["status"] == "invalid" and bad["first_divergence"], bad
            finally:
                path.write_bytes(original)


def test_t14_random_logs_and_mutations(tmp_path, random_policy):
    campaign(tmp_path, random_policy, 8)


@pytest.mark.slow
def test_t14_full_campaign(tmp_path, random_policy, request):
    if not request.config.option.markexpr:
        pytest.skip("use -m slow for the full 1,000-log campaign")
    campaign(tmp_path, random_policy, 1000)


def test_t14_independent_manifest_and_registry(tmp_path, random_policy):
    batch = Batch(tmp_path / "reanchor", [random_job(0, call_cap=2)])
    play_random(batch, random_policy)
    path = batch.root / batch.paths[0]
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    manifest = json.loads((batch.root / "manifest.json").read_bytes())

    def run(rows, *, reanchor):
        altered, tip = encode(rows, rechain=True)
        path.write_bytes(altered)
        anchors = dict(batch.anchors)
        if reanchor:
            updated = deepcopy(manifest)
            updated["episodes"][0]["final_hash"] = tip
            data = canon(updated)
            anchors["manifest_sha"] = digest(data)
            (batch.root / "manifests" / (digest(data)+".json")).write_bytes(data)
        return validate(path, batch.seeds, batch.root, **anchors)

    # Equivalent UTC spelling is external metadata. Its new tip still needs
    # its own commitment. The old barrier remains immutable throughout.
    records[0]["started_utc"] = records[0]["started_utc"].replace("Z", "+00:00")
    assert run(records, reanchor=False)["first_divergence"]["field"] == "final_hash"
    assert run(records, reanchor=True)["ok"]
    for where, field, value in [(1, "tick_before", 1), (0, "job_id", "other-job"), (-1, "haul", 99)]:
        changed = deepcopy(records)
        changed[where][field] = value
        report = run(changed, reanchor=True)
        assert report["first_divergence"]["field"] == field
    for anchor in batch.anchors:
        report = validate(path, batch.seeds, batch.root, **(batch.anchors | {anchor: "0"*64}))
        assert not report["ok"]
