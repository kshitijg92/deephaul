"""Write pilot/RULES_dh03.md, pilot/RULES_dh03loop.md and pilot/step_dh03.txt from the dh-0.2.1 pilot assets.

usage: build_rules.py [--check]

The dh-0.3 texts are the pilot's (pilot/RULES_pilot.md, deephaul/harness/templates/step.txt) with
exactly these edits; --check fails if the committed files differ from what this script writes.
dh-0.3-loop has dh-0.3's edits except the recall sentence, so its recall text is dh-0.2.1's.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deephaul.harness.reasons import CAUSES, SUFFIX  # noqa: E402

GOAL = ("Goal: reach the Floor Depot (row 119) within the budgets; only arrival scores, "
        "and every other outcome scores zero Haul.")
RECALL = ("At most one recall is used per game: status.recalls_used counts uses, "
          "and once it is 1 every recall use or purchase is refused with recall_limit.")
REJECT = ("A reply is rejected when no top-level JSON object in it is a valid envelope holding a valid action. "
          "A rejected reply is ignored entirely, including its notes, and is a counted invalid call: its receipt has "
          f'error bad_action and a reason field naming the cause, followed by "{SUFFIX[2:]}". The reason describes '
          "the last top-level object that has an action key, or else the last object. The causes are "
          + "; ".join(f'"{c}"' for c in CAUSES.values()) + ".")


def rules(version: str = "dh-0.3") -> str:
    s = (ROOT / "pilot/RULES_pilot.md").read_text()
    recall = f"A recall returns to the spawn with cargo. {RECALL} " if version == "dh-0.3" else None
    edits = [
        ("# DeepHaul public rules (dh-0.2.1)\n", f"# DeepHaul public rules ({version})\n"),
        ("A recall returns to the spawn with cargo. ", recall),
        ("Optional model notes have a maximum of 2000 Unicode code points.\n",
         f"Optional model notes have a maximum of 2000 Unicode code points.\n{REJECT}\n"),
        ("## Provinces and sealed ore (dh-0.3 candidate R2c)\n", "## Provinces and sealed ore\n"),
    ]
    for old, new in edits:
        assert s.count(old) == 1, old
        if new is not None:
            s = s.replace(old, new)
    return s


def template() -> bytes:
    t = (ROOT / "deephaul/harness/templates/step.txt").read_bytes()
    old = b"You control a drilling rig in DeepHaul. Reply with one JSON object only.\n"
    assert t.count(old) == 1
    return t.replace(old, b"You control a drilling rig in DeepHaul. " + GOAL.encode() + b" Reply with one JSON object only.\n")


def main():
    targets = {ROOT / "pilot/RULES_dh03.md": rules().encode(), ROOT / "pilot/RULES_dh03loop.md": rules("dh-0.3-loop").encode(),
               ROOT / "pilot/step_dh03.txt": template()}
    if "--check" in sys.argv:
        stale = [str(p) for p, data in targets.items() if p.read_bytes() != data]
        if stale:
            raise SystemExit(f"stale: {stale}")
        print("dh-0.3 and dh-0.3-loop rules and the dh-0.3 template are current")
        return
    for path, data in targets.items():
        path.write_bytes(data)


if __name__ == "__main__":
    main()
