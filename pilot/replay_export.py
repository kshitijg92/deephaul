"""Export pilot episodes for the replay viewer (exploratory; never scored).

usage: replay_export.py OUT.json CALLS.jsonl [CALLS.jsonl ...]
Each episode is re-played through the engine from its logged actions, and the replay is checked
against the logged tick/pos/fuel at every call. Per call it exports the rig state, the action, the
refusal, the model's words around its JSON, and the tiles that became known.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from deephaul.core import engine  # noqa: E402
from deephaul.core import constants as C  # noqa: E402

GLYPH = "~.:=#%^&;X$_"


def compact(a):
    if a is None:
        return "(invalid reply)"
    t = a.get("type")
    if t == "moves":
        return "moves " + a["seq"]
    if t == "move_to":
        return f"move_to ({a.get('x')},{a.get('y')})" + (" confirm" if a.get("confirm") else " preview")
    if t == "return_to_base":
        return "return_to_base" + (" confirm" if a.get("confirm") else " preview")
    if t in ("buy", "use", "switch_bit"):
        return f"{t} {a.get('item') or a.get('bit')}" + (f" {a['dir']}" if a.get("dir") else "") + (f" x{a['qty']}" if a.get("qty") else "")
    if t in ("sell", "jettison"):
        return t + (" " + json.dumps(a["items"]) if a.get("items") else " all")
    return t


def words(raw):
    """The model's text outside its last JSON object (its stated reasoning), trimmed."""
    if not raw:
        return ""
    s = raw.strip()
    k = s.rfind('{"action"')
    if k < 0:
        k = s.find("{")
    return re.sub(r"\s+", " ", s[:k] if k > 0 else "").strip()[:600]


def export(path):
    rows = [json.loads(l) for l in open(path)]
    m = re.search(r"_(\d{4})_(fog|full)\.calls\.jsonl$", path.name)
    seed, variant = int(m.group(1)), m.group(2)
    tag = path.name[: -len(".calls.jsonl")]
    st = engine.reset(seed, engine.make_config(variant=variant))
    prof = C.profile(st.config.profile)
    W, H = prof.width, prof.height
    prev_t, prev_o = np.array(st.know.terrain_k), np.array(st.know.ore_k)
    init = [[int(x), int(y), int(prev_t[y, x]), int(prev_o[y, x])] for y, x in zip(*np.nonzero(prev_t))]
    frames, bad = [], 0
    for r in rows:
        st, full = engine.step(st, r["action"])
        rig = st.rig
        if (st.tick, [rig.x, rig.y], rig.fuel) != (r["tick"], r["pos"], r["fuel"]):
            bad += 1
        t, o = np.array(st.know.terrain_k), np.array(st.know.ore_k)
        ch = np.nonzero((t != prev_t) | (o != prev_o))
        rev = [[int(x), int(y), int(t[y, x]), int(o[y, x])] for y, x in zip(*ch)]
        prev_t, prev_o = t, o
        path = [[e["pos"][0], e["pos"][1]] for e in full.get("events", []) if isinstance(e, dict) and "pos" in e
                and e.get("e") in ("dig", "move", "fall", "step")]
        ev = [e.get("e") for e in full.get("events", []) if isinstance(e, dict)]
        frames.append(dict(i=r["i"], t=st.tick, x=rig.x, y=rig.y, f=rig.fuel, h=rig.hull, cr=rig.credits,
                           cg=list(rig.cargo), tr=list(rig.tiers), out=st.outcome, a=compact(r["action"]),
                           err=r["error"], w=words(r.get("raw", "")), n=(r.get("notes") or "")[:400],
                           rv=rev, p=path, ev=sorted(set(ev))[:8],
                           itr=full.get("interrupted"), ex=full.get("executed")))
    if bad:
        print(f"WARNING {tag}: {bad} replay mismatches", file=sys.stderr)
    truth = dict(t=np.array(st.terrain).tolist(), o=np.array(st.ore).tolist(), hz=np.array(st.hazard != 0).astype(int).tolist())
    vent = bool(st.world.veins is not None and any(getattr(v, "band", "") == "vent seam" for v in st.world.veins)) if hasattr(st.world, "veins") else None
    return dict(tag=tag, seed=seed, variant=variant, W=W, H=H, init=init, frames=frames, truth=truth,
                outcome=st.outcome, haul=engine.haul(st), ticks=st.tick, calls=st.calls, mismatches=bad, vent=vent,
                bands=[list(b) for b in prof.bands], heat=[list(h) for h in C.HEAT_BANDS] if hasattr(C, "HEAT_BANDS") else None)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    eps = [export(Path(p)) for p in sys.argv[2:]]
    out.write_text(json.dumps(dict(episodes=eps), separators=(",", ":")))
    print(out, sum(len(e["frames"]) for e in eps), "frames", out.stat().st_size // 1024, "KB")
