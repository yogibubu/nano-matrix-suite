# SERAPH frozen validation

Run from the MATRIX repository root:

```text
python benchmarks/seraph/run_validation.py
```

The benchmark separates mandatory scientific gates from descriptive timing
and proposal-quality measurements. It checks local continuity, electrostatic
and short-range asymptotes, exact count, fixed-seed identity, bitwise-equivalent
checkpoint restart, and finite continuous hydrogen-bond coordination.

`results.json` records the Git revision and runtime platform. Timing is not a
release gate because it is machine dependent. The guided-versus-Haar comparison
is descriptive and must not be promoted to a universal quality claim without a
larger chemically diverse benchmark.

## Imidazole and uracil microsolvation

The first molecular case study places one to three waters around imidazole and
one to five around uracil. The solute geometries come from the resident
MORPHEUS library. CM5 charges and Mayer bond orders are evaluated from a
B3LYP/6-31+G* density:

```text
python benchmarks/seraph/prepare_microsolvation_observables.py
python benchmarks/seraph/run_microsolvation_cases.py
```

For each solute, 64 complete-quality SERAPH trajectories are generated in
vacuum NPBC with 1536 proposals per addition. Results are separated first by
direct solute hydration-site signature and then by a permutation-invariant
water-oxygen RMSD. Three distinct families are retained for every water count.
The committed JSON, XYZ structures, and overview figure live under
`benchmarks/seraph/microsolvation/`.
