# Tests

Run `pytest` from a git checkout (some server tests read the current commit). A few tests start local server
processes and sandboxes (bubblewrap). The full suite takes 15 to 25 minutes. On a fresh install it ends with no
failures and no errors: 1,888 passed, 20 skipped, 432 expected failures. `tests/studies/` runs each study's
recheck script (`studies/*/recheck.py`), which recomputes the study's README numbers from its data.

- **394 expected failures are tests of the earlier dh-0.2.1 rules.** They pin values of those rules (rule
  constants, golden files, recorded fixtures, hashes), and the engine implements dh-0.3. They are listed in
  [`tests/legacy_dh021.txt`](legacy_dh021.txt) (393 tests, plus `tests/P2/test_p2_check1.py`, which fails
  at import and is reported as one item) and marked by [`tests/conftest.py`](conftest.py). They still run.
  At the tag `dh-0.2.1` they pass, except
  `tests/B2/test_expert_static.py::test_t42_manifest_declares_every_constant`, which there also needs the B2 issue
  log; that log is not in this repository.
- **38 expected failures** are marked in `tests/integration/test_import_graph.py` itself: imports between modules
  that the import contract does not declare.
- **20 skips:** 17 tests need the harness-spike records, which are not in this repository (point
  `DH_HARNESS_SPIKE` at them); one parameter set is empty; and two long runs start only on request:
  `pytest -m b2_sweep` (the scripted bot's 192-episode server sweep) and `pytest -m slow` (1,000 mutated game logs).
