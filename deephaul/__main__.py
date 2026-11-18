"""DeepHaul command-line entry point."""
import argparse
import subprocess
import sys
from importlib import import_module

COMMANDS = {
    "server": "deephaul.server.main",
    "generate-rules": "deephaul.tools.generate_rules",
    "build-dh-api": "deephaul.tools.build_dh_api",
    "check-spec-numbers": "deephaul.tools.check_spec_numbers",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="deephaul", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    module = COMMANDS[args.command]
    if args.command == "server":
        return subprocess.run([sys.executable, "-m", module, *args.args]).returncode
    try:
        target = import_module(module)
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("deephaul."):
            raise
        parser.exit(1, f"{args.command} is not yet available (missing {exc.name})\n")
    entry = getattr(target, "main", None)
    if not callable(entry):
        parser.exit(1, f"{args.command} is not yet available (missing main)\n")
    return entry(args.args)


if __name__ == "__main__":
    raise SystemExit(main())
