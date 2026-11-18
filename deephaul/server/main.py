"""DeepHaul JSON-RPC server. Only trusted process startup selects run authority."""
import argparse
import json
from pathlib import Path
import re
import sys

from deephaul.core.canon import request_canon, strict_loads
from deephaul.schemas.validate import validate
from deephaul.testing import stub_engine as backend  # Wave-2 engine adapter binding.
from .http_shim import make_http_server
from .rpc import Dispatch, dispatch_bytes
from .seeds import SeedStore, read_registry


def serve_stdio(dispatch, source, sink):
    for line in source:
        response = dispatch_bytes(dispatch, line)
        sink.write(request_canon(response) + b"\n")
        sink.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("public", "dev", "harness"), required=True)
    parser.add_argument("--run-id", help="trusted run namespace (default dev for interactive play)")
    parser.add_argument("--run-dir", type=Path, help="concrete run directory, default runs/<run_id>")
    parser.add_argument("--registry-sha", help="independently authorized registry head in this run")
    parser.add_argument("--public-run")
    parser.add_argument("--public-episode")
    parser.add_argument("--started-utc", help="trusted header timestamp (offline default is the build timestamp)")
    parser.add_argument("--engine-git", help="build revision for deployments without a git checkout")
    parser.add_argument("--heldout-manifest", type=Path)
    parser.add_argument("--salt-file", type=Path)
    parser.add_argument("--http-port", type=int, help="serve dev POST /rpc on this loopback port")
    args = parser.parse_args(argv)
    if args.role == "public":
        if not args.public_run or not args.public_episode or args.run_id not in (None, args.public_run):
            parser.error("public startup requires matching --public-run and --public-episode")
    elif args.public_run is not None or args.public_episode is not None:
        parser.error("public bindings require --role public")
    if args.http_port is not None and args.role != "dev":
        parser.error("HTTP is available only under --role dev")
    if bool(args.heldout_manifest) != bool(args.salt_file) or (args.salt_file and args.role != "harness"):
        parser.error("held-out manifest and salt must be supplied together under --role harness")
    run_id = args.public_run or args.run_id or "dev"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        parser.error("invalid run id")
    run_dir = args.run_dir or Path("runs") / run_id
    if args.registry_sha:
        registry = read_registry(run_dir, args.registry_sha)
        if registry["run_id"] != run_id:
            parser.error("authorized head belongs to another run")
    else:
        registry = None
        if (run_dir / "registries").exists():
            parser.error("registered run requires its authorized registry head")
    manifest = None
    if args.heldout_manifest:
        raw = args.heldout_manifest.read_bytes()
        strict_loads(raw)
        manifest = json.loads(raw)
        validate("seed_manifest", manifest)
    seeds = SeedStore(backend=backend, heldout_manifest=manifest,
                      salt=args.salt_file.read_bytes() if args.salt_file else None)
    dispatch = Dispatch(backend=backend, seeds=seeds, run_dir=run_dir, role=args.role, registry=registry,
                        run_id=run_id, engine_git=args.engine_git, started_utc=args.started_utc)
    try:
        if args.role == "public":
            dispatch.bind_public(run_id, args.public_episode)
        if args.http_port is None:
            serve_stdio(dispatch, sys.stdin.buffer, sys.stdout.buffer)
        else:
            with make_http_server(dispatch, args.http_port) as server:
                server.serve_forever()
    finally:
        dispatch.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
