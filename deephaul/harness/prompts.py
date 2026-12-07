"""The two registered byte strings shared by all step-play adapters."""
from pathlib import Path

from deephaul.core import constants as _C
from deephaul.core.canon import canon
from deephaul.core.types import Config

TEMPLATES = Path(__file__).with_name("templates")
REQUEST = b'Return one JSON object with the key "action" (required) and the key "notes" (optional).'
PROBE_REQUEST = b"Return one JSON object with fuel_to_surface (fu), p_hazard (probability) and hold_value (cr)."


def build_prompt(template: bytes, rules: bytes, actions: bytes, notes: str, history,
                 obs: dict, config: Config, probe=None) -> tuple[bytes, bytes]:
    """Only public replies enter HISTORY. Substitution never reinterprets payload bytes."""
    if len(notes) > _C.NOTES_MAX:   # NOTES_MAX is 2000 in every registered rules version (a memory arm raises it)
        raise ValueError(f"notes exceed {_C.NOTES_MAX} code points")
    public = []
    for reply in history:
        if "rec" not in reply:
            public.append(reply)
        elif reply["rec"] == "step":
            public.append(reply["reply_public"])
    blocks = dict(rules=rules, actions=actions, notes=notes.encode(),
                  history=b"\n".join(canon(reply) for reply in public[-12:]),
                  config=canon(dict(action_set=config.action_set, obs_format=config.obs_format)),
                  observation=canon(obs), request=b"REQUEST\n" + REQUEST)
    if probe is not None:
        blocks["request"] = b"PROBE\n" + canon(probe) + b"\n" + PROBE_REQUEST
    system, user = template.split(b"\f")
    def render(part):
        return b"\n".join(blocks[line[1:-1].decode()] if line.startswith(b"{") else line
                          for line in part.split(b"\n"))
    return render(system), render(user)
