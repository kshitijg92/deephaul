"""Hashes, result records and independence evidence for P_B (§6.4, E-011).

Conventions follow the C0 reference vectors: config_hash = sha256(canon(asdict(config))),
world_hash = sha256(canon(state_record(world))), both bare lowercase hex; state hashes
carry the "sha256:" prefix. code_hash covers P_B's own source files (the C0-owned,
import-free __init__.py is excluded, §7.1).
"""
from __future__ import annotations

import ast
import platform
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from deephaul.core.canon import canon
from deephaul.core.hashing import state_hash

HERE = Path(__file__).resolve().parent
PLANNER = "P_B"
SUMMARY_FIELDS = ("objective", "arrived", "outcome", "haul", "arrival_tick", "calls", "initial_state_hash",
                  "config_hash", "code_hash", "world_hash", "cpu_model", "schedule", "checkpoint_parent_sha",
                  "cpu_s", "work_units", "search_seed", "checkpoint_id", "curve")
CACHE_SUBDIR = ("checkpoints", "pb")      # P2-owned run path (§7.1): runs/<run_id>/checkpoints/pb/<job_id>.bin


def sources() -> list[Path]:
    return sorted(p for p in HERE.glob("*.py") if p.name != "__init__.py")


@lru_cache(maxsize=1)
def code_hash() -> str:
    return sha256(canon([[p.name, sha256(p.read_bytes()).hexdigest()] for p in sources()])).hexdigest()


def config_hash(config) -> str:
    return sha256(canon(asdict(config))).hexdigest()


@lru_cache(maxsize=1)
def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def plan_summary(result: dict) -> dict:
    """PlanSummary (E-011): every PlanResult field except actions."""
    return {k: result[k] for k in SUMMARY_FIELDS}


def planner_run(result: dict, *, phase: str, budget_s: float, job_id: str, log: str, log_final_hash: str,
                replays: dict, cpu_s_total: float, work_units_this_run: int) -> dict:
    """The E-011 planner_run row for one validated P_B invocation and its two variant replays."""
    if set(replays) != {"fog", "full"}:
        raise ValueError("a planner_run needs exactly the fog and full replays")
    if result["cpu_s"] > cpu_s_total or work_units_this_run > result["work_units"]:
        raise ValueError("invocation totals exceed cumulative totals")
    return {"planner": PLANNER, "phase": phase, "objective": result["objective"], "budget_s": budget_s,
            "search_seed": result["search_seed"], "schedule": result["schedule"], "job_id": job_id, "log": log,
            "log_final_hash": log_final_hash, "checkpoint_parent_sha": result["checkpoint_parent_sha"],
            "result": plan_summary(result), "cpu_s_total": cpu_s_total,
            "work_units_total": result["work_units"], "work_units_this_run": work_units_this_run,
            "replays": {v: dict(replays[v]) for v in ("fog", "full")}}


def replay_variants(actions, starts: dict, backend) -> dict:
    """Execute one portable action list from each variant's start (dual replay, §6.4)."""
    out = {}
    for variant, state in sorted(starts.items()):
        if state.config.variant != variant:
            raise ValueError("start does not match its variant")
        first = state
        for action in actions:
            state, _ = backend.step(state, action)
        out[variant] = {"arrived": state.outcome == "arrived", "outcome": state.outcome,
                        "haul": backend.haul(state), "arrival_tick": state.tick if state.outcome == "arrived" else None,
                        "calls": state.calls, "initial_state_hash": state_hash(first),
                        "config_hash": config_hash(first.config), "final_state_hash": state_hash(state)}
    return out


def portable(replays: dict) -> bool:
    keys = {(r["arrived"], r["haul"], r["arrival_tick"], r["calls"]) for r in replays.values()}
    return len(keys) == 1


def companion_start(state, backend):
    """Best-effort start of the other variant with the same physical opening (no prefix history).

    V1 derives the registered companion from the fixture descriptor (E-005); this helper is for
    P_B's own portability self-checks only.
    """
    other = "full" if state.config.variant == "fog" else "fog"
    twin = backend.initial_state(state.world, replace(state.config, variant=other), rig=state.rig,
                                 terrain=state.terrain, ore=state.ore, hazard=state.hazard, tick=state.tick,
                                 sold_surface=state.sold_surface)
    k = state.know
    know = replace(twin.know, price_lo=k.price_lo, price_hi=k.price_hi, burn_lo=k.burn_lo, burn_hi=k.burn_hi,
                   dmg_seen=k.dmg_seen, heat_rate_seen=k.heat_rate_seen)
    twin = replace(twin, know=know, calls=state.calls, scan_index=state.scan_index, max_depth=state.max_depth)
    if hasattr(state, "recalls_used"):      # dh-0.3: the rebuilt twin keeps the recall count
        twin = replace(twin, recalls_used=state.recalls_used)
    return twin


def import_edges() -> list[list[str]]:
    """Sorted [importer, imported] module pairs of P_B's sources (absolute, relative and lazy)."""
    edges = set()
    for path in sources():
        mod = "deephaul.planners.b." + path.stem
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Import):
                edges.update((mod, a.name) for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = "deephaul.planners.b" if node.level == 1 else ".".join(
                        "deephaul.planners.b".split(".")[:-(node.level - 1)])
                    target = base + ("." + node.module if node.module else "")
                else:
                    target = node.module
                edges.add((mod, target))
                edges.update((mod, target + "." + a.name) for a in node.names)   # names may be modules
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "__import__":
                edges.add((mod, "__import__"))
            elif isinstance(node, ast.Attribute) and node.attr == "import_module":
                edges.add((mod, "importlib.import_module"))
    return sorted([a, b] for a, b in edges)


def cache_root(run_dir) -> Path:
    """P_B's only writable search artifact root (checkpoints); every cache is in-process."""
    return Path(run_dir).resolve().joinpath(*CACHE_SUBDIR)
