"""Build the replay viewer page from pilot episodes. usage: build_viewer.py OUT.html CALLS.jsonl [...]"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from replay_export import export  # noqa: E402
from deephaul.core import constants as C  # noqa: E402
from deephaul.core.rng import draw, stream  # noqa: E402

import os  # noqa: E402
RUNS_DIR = Path(os.environ.get("DH_RUNS") or next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / "runs_build" / "pilot")  # game logs
MARGIN = RUNS_DIR / "margin"   # margin.py outputs, one JSON per episode tag
NAMES = {"gpt-6.2-astra": "GPT-6.2 Astra (Codex)", "fable52_high_a": "Bot written by Claude Fable 5.2",
         "codex_astra_a": "Bot written by GPT-6.2 Astra (Codex)", "acceptance": "Scripted bot (scan on)", "acceptance-scan-off": "Scripted bot (scan off)",
         "claude-haiku-5-5": "Claude Haiku 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5", "claude-opus-5-5": "Claude Opus 5.5",
         "claude-fable-5-2": "Claude Fable 5.2", "qwen3-8b": "Qwen3 8B", "gpt-oss-20b": "gpt-oss 20B",
         "hf.co_unsloth_Qwen3.8-27B-GGUF-UD-Q3_K_XL": "Qwen3.8 27B (Q3)",
         "opus55_high_a": "Bot written by Claude Opus 5.5 (12 min)", "opus55_high_b": "Bot written by Claude Opus 5.5 (+45 min)",
         "codex_astra_b": "Bot written by GPT-6.2 Astra (Codex), run 2", "codex_astra_20m": "Bot written by GPT-6.2 Astra (Codex, 20 min)",
         "fable52_full_a": "Bot written by Claude Fable 5.2 (full hour)", "fable52_clock_a": "Bot written by Claude Fable 5.2 (clock given)"}


def player(tag):
    backend, rest = tag.split("_", 1)
    model, think = rest.rsplit("_", 3)[0], rest.rsplit("_", 3)[1]
    name = NAMES.get(model, model)
    if backend == "expert":
        return name, "bot"
    if backend == "controller":
        return name, "bot"
    if think not in ("default", "None", "false"):
        name += f" ({'thinking' if think == 'true' else think + ' effort'})"
    return name, "llm"


if __name__ == "__main__":
    out = Path(sys.argv[1])
    eps = []
    for p in sys.argv[2:]:
        ep = export(Path(p))
        ep["player"], ep["kind"] = player(ep["tag"])
        mf = MARGIN / (ep["tag"] + ".json")
        if mf.exists():
            tr = {p["i"]: p for p in json.loads(mf.read_text())[0]["trace"]}
            for f in ep["frames"]:
                p = tr.get(f["i"])
                if p and p.get("reserve") is not None:
                    f["rs"] = p["reserve"]
                    f["nk"] = None if p.get("margin_keep") is None else p["reserve"] - p["margin_keep"]
                    f["nd"] = None if p.get("margin_dump") is None else p["reserve"] - p["margin_dump"]
                    f["esc"] = int(bool(p.get("recall") or p.get("charges")))
        ep["province"] = "vent" if draw(stream(ep["seed"], "province"), 0, 999) < C.PROVINCE_VENT_PERMILLE else "dense"
        eps.append(ep)
    eps.sort(key=lambda e: (e["seed"], e["kind"] != "bot", e["player"]))
    want = os.environ.get("START_TAG")
    start = next((i for i, e in enumerate(eps) if e["tag"] == want), None)
    start = start if start is not None else next((i for i, e in enumerate(eps) if e["kind"] == "llm" and e["outcome"] == "arrived"),
                 next((i for i, e in enumerate(eps) if e["kind"] == "llm"), 0))
    for e in eps:
        e["seed"] = str(e["seed"])   # fresh seeds exceed 2**53; JS numbers would round them
    data = dict(episodes=eps, start=start,
                footer="Exploratory pilot on the dh-0.3 candidate rules (R2c), fog variant, pilot seeds 9000+ and 16 fresh random seeds (the long seed numbers). "
                       "LLMs play step by step through the benchmark's own prompt and parser; each call returns one action. "
                       "The scripted bot is the benchmark's reference expert. Blocked counts calls where the game refused the action "
                       "or the rig could not move at all (for example digging into keel rock without a charge); invalid means "
                       "the reply had no valid action. "
                       "Bots written by a model were authored in an isolated sandbox against dev seeds and run here with no network or files. "
                       "Fuel to get out: after every call the rig state is copied and driven to the surface and to the depot along the "
                       "best route on the real map at true costs; shading marks calls where the fuel carried no longer covers that route "
                       "(not shown while a recall or charge is carried, since those open exits the check cannot see).")
    html = (HERE / "viewer_template.html").read_text().replace("/*DATA*/", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    out.write_text(html)
    print(out, len(eps), "episodes", out.stat().st_size // 1024, "KB")
