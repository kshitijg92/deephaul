from hashlib import sha256
import os
import textwrap

import pytest

from deephaul.core.canon import request_canon
from deephaul.harness.sandbox import PolicySandbox, _report
from deephaul.schemas.validate import validate
from deephaul.testing.fixtures import corpus, recorded_observations


def policy(methods):
    return "class Policy:\n" + textwrap.indent(textwrap.dedent(methods), "    ") + "\nmake_policy = Policy\n"


def test_namespaces_pipes_and_public_api(pack, frames, monkeypatch, tmp_path):
    secret = tmp_path / "private"
    secret.write_text("only the trusted parent can read this")
    monkeypatch.setenv("DH_TEST_PRIVATE", "never pass this")
    code = policy(f"""
        def reset(self, info):
            import os, sys, resource
            from pathlib import Path
            import socket
            try: socket.socket()
            except PermissionError: pass
            else: raise AssertionError("socket available")
            from dh_api.obs import decode_obs
            import numpy
            assert os.getpid() == 1
            assert sys.flags.isolated and 'DH_TEST_PRIVATE' not in os.environ
            assert resource.getrlimit(resource.RLIMIT_AS)[1] == 2 << 30
            assert not Path({str(secret)!r}).exists()
            assert not Path('/proc/self/environ').exists()
            assert not Path('/opt/dh/dev_client.py').exists()
            assert not Path({__import__('pwd').getpwuid(os.getuid()).pw_dir!r}).exists()
            for fd in range(5, 100):
                try: os.fstat(fd)
                except OSError: continue
                raise AssertionError(fd)
            for name in ['deephaul','worldgen','rng','state','pytest','hypothesis']:
                try: __import__(name)
                except ImportError: continue
                raise AssertionError(name)
            try: Path('/opt/dh/submission/tmp').touch()
            except OSError: pass
            else: raise AssertionError('writable deployment')
            Path('/tmp/check').touch()
            self.calls = 0
        def act(self, obs):
            from dh_api.obs import decode_obs
            from dh_api.local_preview import plan_path
            kv = decode_obs(obs)
            assert kv.rig.x == obs['status']['pos'][0]
            assert plan_path(kv, (kv.rig.x, kv.rig.y))['seq'] == ""
            self.calls += 1
            print('not a protocol message')
            return {{'type':'moves','seq':'D' * self.calls}}
        def answer_probe(self, obs, probe):
            self.calls = 99
            return {{'p_hazard':0.2, 'hold_value':'unknown', 'extra':True}}
    """)
    # The static checker rejects computed import targets in a submission. The
    # V1-style adversarial fixture is installed after that independent check.
    bundle = pack(policy("def reset(self, info): pass"))
    (bundle.root / "submission/policy.py").write_text(code)
    with PolicySandbox(bundle.root) as runner:
        reset = runner.request("reset", frames[0]["request"]["params"])
        assert reset.frame == frames[0]["response"], os.pread(runner.stderr.fileno(), 8192, 0)
        assert runner.supports_probe
        obs = recorded_observations()[0]
        assert runner.request("act", dict(obs=obs)).frame == frames[1]["response"]
        req = dict(obs=obs, probe=frames[2]["request"]["params"]["probe"])
        reply = runner.request("probe", req)
        assert request_canon(reply.frame["result"]) == b'{"extra":true,"hold_value":"unknown","p_hazard":0.2}'
        assert runner.request("act", dict(obs=obs)).frame["result"] == {"type":"moves", "seq":"DD"}


def test_action_corpus_on_installed_pipes(pack, frames):
    cases = corpus("action")
    bundle = pack(policy(f"""
        def reset(self, info):
            self.actions = iter({[r['input'] for r in cases]!r})
        def act(self, obs): return next(self.actions)
    """))
    with PolicySandbox(bundle.root) as runner:
        info = dict(frames[0]["request"]["params"]["info"], profile="default", width=32, height=120)
        assert runner.request("reset", dict(info=info)).frame["error"] is None
        assert not runner.supports_probe
        for case in cases:
            answer = runner.request("act", frames[1]["request"]["params"])
            valid = case["expected"]["valid"]
            assert answer.frame["error"] == (None if valid else "bad_json"), case["id"]
            assert answer.frame["result"] == (case["input"] if valid else None)
            validate("call_provenance", answer.provenance())


@pytest.mark.parametrize("operation,expected", [
    ("raise ValueError()", "exception"),
    ("return {1, 2}", "bad_json"),
    ("while True: pass", "timeout"),
    ("import os; os._exit(2)", "crash"),
    ("import time; time.sleep(20)", "timeout"),
])
def test_limits_and_state(pack, frames, operation, expected):
    bundle = pack(policy(f"""
        def reset(self, info): self.n = 0
        def act(self, obs):
            self.n += 1
            if self.n == 1:
                {operation}
            return {{'type':'scan'}}
    """))
    with PolicySandbox(bundle.root) as runner:
        assert runner.request("reset", frames[0]["request"]["params"]).frame["error"] is None
        reply = runner.request("act", frames[1]["request"]["params"])
        assert reply.frame["error"] == expected
        evidence = reply.provenance()["runner"]
        assert evidence["bytes_sha"] == (sha256(reply.received).hexdigest() if reply.received else None)
        answer = runner.request("act", frames[1]["request"]["params"]).frame
        if expected == "crash" or "sleep" in operation:
            assert runner.dead and answer["error"] == "crash"
        else:
            assert not runner.dead and answer["result"] == {"type": "scan"}


def test_reset_failure_never_restarts(pack, frames):
    bundle = pack(policy("def reset(self, info): raise ValueError()"))
    with PolicySandbox(bundle.root) as runner:
        assert runner.request("reset", frames[0]["request"]["params"]).frame["error"] == "exception"
        assert runner.request("act", frames[1]["request"]["params"]).frame["error"] == "crash"
        with pytest.raises(ValueError, match="twice"):
            runner.request("reset", frames[0]["request"]["params"])


def test_metrics_validation():
    report = dict(i=4, guard_hits=3, ess=0.5, proposals=8, accepted=1, completions=2, rebuilds=0)
    def line(obj):
        return b"DH_METRICS " + request_canon(obj) + b"\n"
    assert _report(line(report), 4)["guard_hits"] == 3
    for row in [dict(report, i=5), dict(report, guard_hits=True), dict(report, ess=-1),
                dict(report, extra=0), dict(report, completions=2.5)]:
        assert _report(line(row), 4) is None
    assert _report(line(report) * 2, 4) is None


@pytest.mark.parametrize("operation,expected", [
    ("import os; os._exit(3)", "crash"),
    ("import time; time.sleep(30)", "timeout"),
    ("while True: pass", "timeout"),
    ("return [1, 2]", None),
    ("return {1, 2}", "bad_json"),
])
def test_probe_failure_discards_only_the_fork(pack, frames, operation, expected):
    bundle = pack(policy(f"""
        def reset(self, info): self.n = 0
        def act(self, obs):
            self.n += 1
            return {{'type':'moves','seq':'R'*self.n}}
        def answer_probe(self, obs, probe):
            self.n = 99
            {operation}
    """))
    with PolicySandbox(bundle.root) as runner:
        assert runner.request("reset", frames[0]["request"]["params"]).frame["error"] is None
        assert runner.request("act", frames[1]["request"]["params"]).frame["result"]["seq"] == "R"
        got = runner.request("probe", frames[2]["request"]["params"])
        assert got.frame == {"id": 3, "result": None, "error": expected}
        assert not runner.dead
        assert runner.request("act", frames[1]["request"]["params"]).frame["result"]["seq"] == "RR"


@pytest.mark.parametrize("raw", [
    b'{"id":2,"id":2,"result":null,"error":null}\n',
    b'{"id":1,"result":null,"error":null}\n',
    b'{"id":2,"result":{},"error":null}\n',
    b'{"id":2,"result":{"type":"scan"},"error":null,"extra":1}\n',
    b'{"id":2,"result":{"type":"move_to","x":0,"y":1.0000000000000001},"error":null}\n',
    b'\xff\n',
])
def test_malformed_response_evidence(pack, frames, raw):
    bundle = pack(policy("def reset(self, info): pass"))
    # Transport double at the untrusted end of the real inherited pipes.
    (bundle.root / "policy_runner.py").write_text(f"""
import os, sys
print("DH_RUNNER_READY", file=sys.stderr, flush=True)
with os.fdopen(3,"rb") as requests:
    requests.readline()
    os.write(4,b'{{"id":1,"error":null,"result":null}}\\n')
    requests.readline()
    os.write(4,{raw!r})
    requests.readline()
""")
    with PolicySandbox(bundle.root) as runner:
        runner.request("reset", frames[0]["request"]["params"])
        reply = runner.request("act", frames[1]["request"]["params"])
        assert reply.frame["error"] == "bad_json"
        evidence = reply.provenance()
        assert evidence["raw"] == '{"action":null}' and not evidence["valid"]
        assert evidence["runner"]["bytes_sha"] == sha256(raw).hexdigest()
        assert evidence["runner"]["raw"] == (None if raw == b"\xff\n" else raw.decode())


def test_episode_cpu_limit_is_permanent(pack, frames, monkeypatch):
    bundle = pack(policy("def reset(self, info): pass"))
    with PolicySandbox(bundle.root) as runner:
        runner.request("reset", frames[0]["request"]["params"])
        monkeypatch.setattr("deephaul.harness.sandbox.EPISODE_CPU_NS", 1)
        for _ in range(2):
            assert runner.request("act", frames[1]["request"]["params"]).frame["error"] == "crash"
        assert runner.dead


def test_image_failure_is_a_launcher_outage(pack, frames):
    bundle = pack(policy("def reset(self, info): pass"))
    (bundle.root / "policy_runner.py").unlink()
    with PolicySandbox(bundle.root) as runner:
        with pytest.raises(RuntimeError, match="launcher failed"):
            runner.request("reset", frames[0]["request"]["params"])
        assert not runner.calls
