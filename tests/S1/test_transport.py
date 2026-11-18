from dataclasses import asdict
from io import BytesIO
import json
import subprocess
import sys

from deephaul.core.canon import canon
from deephaul.core.rng import seed_commitment
from deephaul.testing import stub_engine as engine
from deephaul.server import http_shim, rpc
from tests.S1.conftest import params, request, sha


def invoke(args, frames):
    result = subprocess.run([sys.executable, "-m", "deephaul", "server", *args],
                            input=b"".join(f+b"\n" for f in frames), capture_output=True,
                            timeout=15, check=True)
    assert result.stderr == b""
    return [json.loads(line) for line in result.stdout.splitlines()]


def test_registered_subprocess_and_public_restore(run):
    directory = run.path / "registries"
    directory.mkdir()
    run_id = run.head["run_id"]
    # The CLI seed store resolves descriptor-backed states. Use its physical dev seed.
    row = run.row.copy()
    row.update(seed_ref="dev:000", seed_commitment=seed_commitment(0), config=asdict(engine.make_config()))
    head = dict(run.head, rows=[row])
    raw = canon(head)
    (directory / (sha(raw)+".json")).write_bytes(raw)
    args = ["--run-dir", str(run.path), "--run-id", run_id, "--registry-sha", sha(raw)]
    start_params = params(head, row)
    start_frame = canon(request("episode.start", start_params))
    start, parse_error = invoke([*args, "--role", "harness"], [start_frame, b"invalid"])
    assert parse_error == rpc.error_frame(-32700)
    eid = start["result"]["episode_id"]
    play = canon(request("play.act", dict(episode_id=eid, i=1, action={"type":"end_run"})))
    response, cached, forbidden, unknown = invoke(
        [*args, "--role", "public", "--public-run", run_id, "--public-episode", eid],
        [play, play, canon(request("episode.resume", {})),
         canon(request("play.act", dict(episode_id="e-00000000", i=1, action=None)))])
    assert response == cached and response["result"]["done"]
    assert forbidden["error"]["code"] == -32001 and unknown["error"]["code"] == -32002
    restored_start, cursor, final = invoke([*args, "--role", "harness"],
        [start_frame, canon(request("episode.resume", dict(run_id=run_id, episode_id=eid))),
         canon(request("episode.finalize", dict(episode_id=eid)))])
    assert restored_start == start and cursor["result"]["history"] == [response["result"]["reply"]]
    assert final["result"]["calls"] == 1


def test_dev_subprocess_and_heldout_isolation(tmp_path):
    from deephaul.testing.fixtures import corpus
    incoming = next(c["input"] for c in corpus("rpc") if c["id"] == "episode.start-valid")
    args = ["--role", "dev", "--run-id", incoming["params"]["run_id"], "--run-dir", str(tmp_path)]
    bad = request("episode.start", dict(incoming["params"], seed_ref="heldout:H000"))
    start, denied, forbidden = invoke(args, [canon(incoming), canon(bad), canon(request("harness.reveal_truth", {}))])
    assert start["result"]["observation"]["status"]["calls_used"] == 0
    assert denied["error"]["code"] == -32602 and forbidden["error"]["code"] == -32001
    assert invoke(args, [canon(incoming)]) == [start]
    for role in ("public", "dev"):
        public = ["--public-run", "dev", "--public-episode", "e-00000000"] if role == "public" else []
        proc = subprocess.run([sys.executable, "-m", "deephaul.server.main", "--role", role, *public,
                               "--heldout-manifest", "absent", "--salt-file", "absent"],
                              capture_output=True, timeout=10)
        assert proc.returncode != 0 and proc.stdout == b"" and b"under --role harness" in proc.stderr


def test_http_frames_and_loopback_binding(run, monkeypatch):
    # Exercise the real HTTP wire parser on streams, including in socket-disabled build environments.
    from types import SimpleNamespace
    from unittest.mock import Mock
    import pytest
    with pytest.raises(ValueError):
        http_shim.make_http_server(run.dispatch)
    dispatch = run.server("dev")
    monkeypatch.setattr(http_shim, "HTTPServer", lambda address, handler: (address, handler))
    addr, handler = http_shim.make_http_server(dispatch, 9111)
    assert addr == ("127.0.0.1", 9111)
    def post(body, path="/rpc"):
        stream = BytesIO(b"POST " + path.encode() + b" HTTP/1.0\r\nContent-Length: "
                         + str(len(body)).encode() + b"\r\n\r\n" + body)
        sock = Mock()
        sock.makefile.return_value = stream
        handler(sock, ("127.0.0.1", 1), SimpleNamespace())
        return b"".join(c.args[0] for c in sock.sendall.call_args_list)
    body = canon(request("session.hello", {}))
    header, content = post(body).split(b"\r\n\r\n", 1)
    assert b"200" in header and json.loads(content) == dispatch(json.loads(body))
    for invalid in (b"\xff", b"{}{}", b"NaN"):
        assert json.loads(post(invalid).split(b"\r\n\r\n")[1]) == rpc.error_frame(-32700)
    assert b"404" in post(body, "/other").split(b"\r\n", 1)[0]


def test_public_retains_writer_lock_until_close(run):
    import fcntl
    import pytest
    run.start()
    public = run.server("public")
    public.bind_public(run.head["run_id"], run.eid)
    try:
        with run.log.open("r+b") as file, pytest.raises(BlockingIOError):
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert public(request("play.act", dict(episode_id=run.eid, i=1, action=None)))["result"]["reply"]["error"] == "bad_action"
    finally:
        public.close()
    assert run.cursor()["result"]["calls"] == 1
