"""Time default-budget local dive episodes on dev 0..31 through S1, H1 sealing and V1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from multiprocessing import get_context
import resource
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

from offline_episode import Episode


def execute(case):
    root, variant, seed = case
    start = perf_counter()
    episode = Episode(root, variant=variant, seed=seed, scenario="dive")
    assert episode.play()["status"] == "final"
    rows = episode.seal()
    sealed = perf_counter()
    assert episode.replay()["status"] == "valid_final"
    return dict(variant=variant, calls=rows[-1]["calls"], collection_s=sealed-start, replay_s=perf_counter()-sealed)


def rss_tree(pid):
    """Current sum of resident pages in the worker tree, sampled externally to gameplay."""
    total = 0
    todo = [pid]
    seen = set()
    while todo:
        child = todo.pop()
        if child in seen:
            continue
        seen.add(child)
        proc = Path("/proc") / str(child)
        try:
            total += int((proc / "statm").read_text().split()[1])
            for task in (proc / "task").iterdir():
                todo.extend(map(int, (task / "children").read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total * os.sysconf("SC_PAGE_SIZE")


def tree_cpu():
    usage = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(r.ru_utime + r.ru_stime for r in usage)


def benchmark(workers, seeds):
    stopped = Event()
    peak = 0

    def sample():
        nonlocal peak
        while not stopped.is_set():
            peak = max(peak, rss_tree(os.getpid()))
            stopped.wait(0.1)

    with TemporaryDirectory() as folder:
        cases = [(Path(folder) / f"{v}-{s}", v, s) for s in range(seeds) for v in ("fog", "full")]
        start, cpu = perf_counter(), tree_cpu()
        monitor = Thread(target=sample)
        monitor.start()
        try:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                results = list(pool.map(execute, cases))
        finally:
            stopped.set()
            monitor.join()
        elapsed = perf_counter()-start
        print(json.dumps(dict(workers=workers, episodes=len(results), wall_s=elapsed,
                              episodes_s=len(results)/elapsed, tree_cpu_s=tree_cpu()-cpu,
                              sampled_peak_tree_MiB=peak/(1024**2),
                              calls=sum(r["calls"] for r in results),
                              per_variant={v: {k: sum(r[k] for r in results if r["variant"] == v)/seeds
                                               for k in ("collection_s", "replay_s")} for v in ("fog","full")})),
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--seeds", type=int, default=32)
    args = parser.parse_args()
    for workers in args.workers:
        benchmark(workers, args.seeds)
