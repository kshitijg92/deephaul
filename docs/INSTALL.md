# Install

DeepHaul needs Python 3.12 or newer. The engine depends only on numpy. It was built and run on Linux; the engine
itself is plain Python, but the sandbox tests and the command-line model harness expect Linux.

```
git clone https://github.com/kshitijg92/deephaul && cd deephaul
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"         # the engine, the `deephaul` command, and what the tests need
```

If `python3 -m venv` fails because `ensurepip` is missing (some Linux distributions ship Python without it), either
install the distribution's venv package (for example `apt install python3-venv`) or create the environment with
virtualenv's single-file installer:

```
curl -sSLo /tmp/virtualenv.pyz https://bootstrap.pypa.io/virtualenv.pyz
python3 /tmp/virtualenv.pyz .venv && . .venv/bin/activate
pip install -e ".[test]"
```

Optional parts:

| Command | Adds | Needed for |
|---|---|---|
| `pip install -e ".[charts]"` | matplotlib | re-drawing the charts in `results/charts/` |
| `pip install -e ".[bench]"` | the openai and anthropic SDKs | playing models through a vendor API |
| `pip install -e ".[lp]"` | scipy | `scripts/dh03/upper_bound_lp.py` (the linear-programming upper bound) |
| `pip install huggingface_hub` | the dataset client | `python pilot/rescore.py --download` |

## Check the install

```
deephaul --help
python pilot/run_pilot.py expert acceptance 5454311876857534423 fog out/demo --rules dh-0.3
```

The second command plays one game of the scripted bot on Round 2 map 3 in about ten seconds and prints a summary
row that is the same on every machine: `"outcome": "arrived", "haul": 6000, "ticks": 2730, "calls": 258` (the same
values as the map's row in `results/round2/bot_results.csv`). The engine is deterministic, so a different Haul means a
different engine.

## Run the tests

```
pytest                     # 15 to 25 minutes
pytest tests/E1 -q         # one module
```

Run the tests from a git checkout: some server tests read the current commit. A few start local server processes
and sandboxes (bubblewrap). Tests that are known to fail on this release are marked as expected failures;
[`tests/README.md`](../tests/README.md) says which and why.

## Notes

- Nothing in the package talks to the network. Only the harness backends do, when you ask them to play a model.
- Scripts under `pilot/` and `scripts/` read game logs from `runs_build/pilot/` in the checkout, or from the folder
  named by the environment variable `DH_RUNS` (for example the `logs/` folder of the log dataset).
