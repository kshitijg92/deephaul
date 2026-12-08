"""Dev game server for controller authoring. Runs OUTSIDE the author's sandbox.

usage: devserver.py SOCKET_PATH LOGFILE
JSON lines over a unix socket. Requests: {"op":"start","seed":S,"variant":"fog"|"full"} with S in 9500-9599,
{"op":"act","action":{...}}. Replies carry the observation (and the public reply); start also returns info.
Only dev seeds are served; the engine never enters the sandbox.
"""
import json
import os
import socketserver
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deephaul.core import constants as C  # noqa: E402
from deephaul.core import engine  # noqa: E402
from deephaul.core.wire import enrich_observation, public_reply  # noqa: E402

DEV = range(9500, 9600)
LOG = open(sys.argv[2], "a")


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        state = None
        for line in self.rfile:
            try:
                req = json.loads(line)
                if req.get("op") == "start":
                    seed, variant = int(req["seed"]), req.get("variant", "fog")
                    if seed not in DEV or variant not in ("fog", "full"):
                        raise ValueError("dev seeds are 9500-9599; variant fog or full")
                    state = engine.reset(seed, engine.make_config(variant=variant))
                    cfg, prof = state.config, C.profile(state.config.profile)
                    info = dict(mode=cfg.mode, variant=cfg.variant, profile=cfg.profile, width=prof.width, height=prof.height,
                                action_set=cfg.action_set, tick_budget=cfg.tick_budget, call_cap=cfg.call_cap,
                                rules_version=cfg.rules_version)
                    out = dict(info=info, obs=enrich_observation(engine.observe(state), None))
                    LOG.write(json.dumps(dict(op="start", seed=seed, variant=variant)) + "\n")
                elif req.get("op") == "act":
                    if state is None:
                        raise ValueError("start an episode first")
                    state, full = engine.step(state, req.get("action"))
                    pub = public_reply(full)
                    out = dict(obs=enrich_observation(engine.observe(state), pub), reply=pub, outcome=state.outcome,
                               haul=engine.haul(state) if state.outcome != "running" else None)
                    if state.outcome != "running":
                        LOG.write(json.dumps(dict(op="end", outcome=state.outcome, haul=out["haul"], calls=state.calls)) + "\n")
                else:
                    raise ValueError("op must be start or act")
            except Exception as e:  # report, keep serving
                out = dict(error=str(e)[:300])
            LOG.flush()
            self.wfile.write((json.dumps(out, separators=(",", ":")) + "\n").encode())
            self.wfile.flush()


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


if __name__ == "__main__":
    path = sys.argv[1]
    if os.path.exists(path):
        os.unlink(path)
    with Server(path, Handler) as srv:
        os.chmod(path, 0o666)
        srv.serve_forever()
