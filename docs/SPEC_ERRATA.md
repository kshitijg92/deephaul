# DeepHaul dh-0.2.1 errata

The reference implementation follow-up in the fix list records the upstream code changes needed for conformance with §9.3. V2 can implement the patched contract directly.

## E-001: which §9.3 oracle wins

`docs/reviews/sol_rule_oc2/verdict_ref.py` is an upstream input, not the normative contract. Where it and §9.3 / §§4.7, 6.4 disagree, **the patched spec text wins**, specifically on the four items listed under "Reference implementation follow-up" in `docs/FIXLIST.md`:

1. exact rational comparison of endpoints and marginal-label means (the five exact-margin panels of §9.3 must return `power-limited`);
2. a missing or unaudited UB is reported as unavailable (null, with a reason), never as `UB_over_ref = 1.0`; `+inf` for zero FRP resamples; extended-real percentile interpolation;
3. clause-2 job joining, K2 eligibility and per-model harness gates come before array allocation; certification uses the §6.4 certificate checks and the cumulative union of cold violations at the reached look (not the reference's older `certify_reference` helper);
4. retries and setup use the shared-reservation entry point; the 400 preflight launches have a separate ledger; reservations survive restart.

V2 reuses from `verdict_ref.py` unchanged: the 20 verdict/reason cells, the registered joint draws (B = 10,000, `default_rng(0)`), and the percentile ranks. V2's tests must cover both the `verdict_ref.py` fixtures that are still valid and the five exact-margin panels.
