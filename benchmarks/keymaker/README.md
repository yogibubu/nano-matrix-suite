# Keymaker language-contract benchmark

`../../tests/fixtures/keymaker/language_v1.json` freezes the deterministic contract for the boundary
between a chemical request and a MATRIX workflow plan.  It contains equivalent
English and Italian formulations for every workflow available in Keymaker,
together with ambiguous, unsupported and underspecified requests.

`../../tests/fixtures/keymaker/freeform_v1.json` exercises the complete one-sentence compiler in English and
Italian.  It checks typed QM requirements, requests with one missing field,
contradictory backend/method/basis combinations and named remote execution.

The benchmark does not reward a plausible prose answer.  A case passes only
when:

1. the intent status is exact;
2. a resolved request selects the expected versioned recipe;
3. an unresolved request selects no recipe;
4. extracted scientific requirements match the frozen free-form expectation;
5. intent compilation never authorizes execution.

Run it from any checkout with:

```bash
python tools/benchmarks/run_keymaker_intent_benchmark.py
python tools/benchmarks/run_keymaker_intent_benchmark.py --json
```

Future AI-backed compilers must run the same cases and may add probabilistic
metrics over repeated trials.  They cannot weaken the deterministic safety
contract or use raw numerical arrays as conversational context.
