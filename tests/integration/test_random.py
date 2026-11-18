"""Wave-2 T56 with ordinary, full-budget fog Haul episodes on 50 dev seeds."""
from time import perf_counter

from v1_batch import Batch, play_random, random_job


def test_t56_real_server_random(tmp_path, random_policy):
    batch = Batch(tmp_path / "dev-random", [random_job(i) for i in range(50)])
    start = perf_counter()
    calls = play_random(batch, random_policy)
    elapsed = perf_counter() - start
    from deephaul.tools.replay import validate
    start = perf_counter()
    for path in batch.paths:
        report = validate(batch.root / path, batch.seeds, batch.root, **batch.anchors)
        assert report["status"] == "valid_final", report
    assert len(set(batch.paths)) == 50
    print(f"T56: 50 episodes, {calls} calls; collect/seal {elapsed:.2f}s, replay {perf_counter()-start:.2f}s")
