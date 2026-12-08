#!/usr/bin/env python3
"""A stand-in for a local Ollama server, so the model harness can be run end to end with no model and no keys.

    python scripts/ollama_stub.py &                    # listens on 127.0.0.1:11435
    OLLAMA_URL=http://127.0.0.1:11435/api/chat python pilot/run_pilot.py ollama stub SEED fog OUT --rules dh-0.3 --probes 0

It answers every /api/chat request with the next reply of a fixed script (three moves, a recall purchase and use,
which the game rejects on the way down, then end_run) and answers forecast probes with a constant. The game is played by the real engine and harness; only
the model is replaced. Stop it with Ctrl-C (or kill the background job).
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = ['{"action":{"type":"moves","seq":"DDDD"}}', '{"action":{"type":"moves","seq":"RRDD"}}',
          '{"action":{"type":"buy","item":"recall"}}', '{"action":{"type":"moves","seq":"DDDD"}}',
          '{"action":{"type":"use","item":"recall"}}', '{"action":{"type":"end_run"}}']
PROBE_ANSWER = '{"fuel_to_surface": 0, "p_hazard": 0.1, "hold_value": 0}'


class Handler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        user = next((m.get("content", "") for m in body.get("messages", []) if m.get("role") == "user"), "")
        if "\nPROBE\n" in user:
            content = PROBE_ANSWER
        else:
            content = SCRIPT[min(Handler.calls, len(SCRIPT) - 1)]
            Handler.calls += 1
        out = json.dumps({"model": body.get("model"), "message": {"role": "assistant", "content": content},
                          "done": True, "done_reason": "stop", "prompt_eval_count": len(user) // 4,
                          "eval_count": len(content) // 4, "total_duration": 0}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=11435)
    a = ap.parse_args()
    print(f"ollama stub on 127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
