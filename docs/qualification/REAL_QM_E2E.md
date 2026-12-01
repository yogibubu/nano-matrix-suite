# Real-QM end-to-end qualification

The deterministic MATRIX test suite excludes the `external_qm` marker. Real
QM qualification is an explicit release or scientific-validation operation;
it must never be reported as a deterministic unit-test result.

Generate a local provenance-bearing report with:

```bash
python tools/qualification/real_qm_e2e.py \
  --output artifacts/real-qm-e2e/glycine/real-qm-e2e-report.json
```

The final multi-host report must use schema
`matrix.keymaker.real-qm-e2e-report.v2`, retain the generating repository
commit, UTC timestamp and source-geometry SHA-256, and contain the completed
ORACLE and MAC-STUDIO results required by the qualification test.

Run the explicit qualification gate with:

```bash
python -m pytest -m external_qm tests/test_real_qm_e2e_report.py
```

If the report is absent or incomplete, this command fails closed. The normal
`python -m pytest` suite neither launches external calculations nor treats a
missing qualification artifact as a software regression.

## Baker transition-state qualification

The complete LINK qualification is deliberately separate from the compact
glycine smoke test. Its frozen acceptance contract is
`benchmarks/smith/baker_ts/link_final_reference/manifest.json`.

The manual GitHub Actions workflow `scientific-qualified.yml` exposes the
boolean `run_baker_ts` input. When enabled, it assigns all 25 cases to
MAC-STUDIO. The host writes a provenance-bearing shard; an Ubuntu aggregation
job rejects missing or duplicate cases and runs the explicit `external_qm`
gate against the merged report.

The same operation can be run directly on a qualified host with:

```bash
python tools/qualification/baker_ts_qualification.py run-shard \
  --run-root /qualified/scratch/baker-ts-mac-studio \
  --cases all --host mac-studio.example.invalid --workers 3 \
  --output mac-studio-shard.json
```

Build the aggregate report with:

```bash
python tools/qualification/baker_ts_qualification.py merge \
  --report mac-studio-shard.json \
  --output artifacts/baker-ts-qualification/report.json
MATRIX_BAKER_TS_QUALIFICATION_REPORT=artifacts/baker-ts-qualification/report.json \
  python -m pytest -m external_qm tests/test_baker_ts_external_qualification.py
```

The gate requires all 25 TS optimizations to converge, enforces the per-case
iteration ceilings, checks the approximate Hessian index, and compares final
energies and aligned geometries with the frozen contract. The contract also
loads and verifies the independent exact-Hessian reference
`link_final_reference/exact_frequency_validation.json`, including its digest,
complete frequency spectra, mode irreps and source-artifact hashes.

The exact Cartesian PBE0/def2-SVP Hessians were evaluated at the frozen LINK
geometries with `Freq Symmetry=Follow`; no optimization, geometry projection,
symmetry lowering or imaginary-frequency cutoff was used. All 25 structures
have exactly one totally symmetric imaginary mode. Twenty-three are
first-order saddles in the full vibrational space. TS20 and TS22 preserve
$C_s$ and each has one additional symmetry-breaking $A''$ imaginary mode, so
the frozen contract reports them explicitly as symmetry-constrained
first-order saddles with full-space Hessian index two.

Symmetry lowering is never part of the frozen qualification or an automatic
optimizer response. When a scientist explicitly requests a search outside
the retained group, a separate preprocessing command can displace an
index-two structure along its unique non-totally-symmetric imaginary mode:

```bash
python tools/examples/distort_transition_state.py \
  --frequency-log exact-frequency.log \
  --source-xyzin symmetric-ts.xyzin \
  --maximum-atom-displacement-angstrom 0.05 \
  --direction plus \
  --output-xyzin distorted.xyzin \
  --output-report distortion.json \
  --allow-symmetry-lowering
```

The consent flag is mandatory and omission is fail-closed before either
output is written. The source geometry is not modified, must match the exact
Hessian geometry, and supplies the frozen ORACLE reaction kernel. The command
materializes a self-contained distorted TS artifact and rebuilds its C1 SONIC
chart while retaining that reaction identity. The report records the source
hash and point group, selected frequency/mode/irrep, signed branch, requested
Cartesian amplitude, inherited reaction kernel, output hash, SONIC rank and
point group detected after the distortion. Locating and exactly classifying
the resulting unconstrained stationary point remain separate, explicitly
authorized QM operations.

New exact-frequency results are generated on MAC-STUDIO with:

```bash
python tools/qualification/baker_ts_frequency_qualification.py run-shard \
  --run-root /qualified/scratch/baker-ts-frequency-mac-studio \
  --cases all --host mac-studio.example.invalid --executable /qualified/bin/gdv \
  --workers 3 --backend-threads 4 --memory-gb 8 \
  --output mac-studio-frequency-shard.json
```

The merge is fail-closed for an exact, non-overlapping 25-case cover and
accepts a case only when it has one totally symmetric imaginary mode.
Full-space Hessian index and symmetry-breaking modes remain mandatory
diagnostics and are never silently converted into pass/fail thresholds.

Every case also writes `qualification_run.json`. This fail-closed attestation
binds the optimizer summary and runtime method manifest to the repository
commit, host, exact launch command, frozen input identities and launcher return
code. The aggregate v2 report requires every shard to come from the checked-out
commit and rejects missing, stale, relabelled or duplicate results.
