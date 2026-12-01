# GIC Regression Corpus

`tests/fixtures/test_molecules` is the imported MATRIX `test_molecules`
corpus. It contains demanding molecular inputs for GICForge, topology, ring,
out-of-plane, Z-matrix and Gaussian-adapter regressions.

The corpus is intentionally versioned because it is small enough for the MATRIX
repository and because GIC regressions need stable input files. Runtime caches
and generated project outputs still belong outside git.

Current import source:

```text
/example/local-workspace/test_molecules
```

The copied corpus excludes local OS artifacts such as `.DS_Store`, but keeps
scientific `.log` and `.out` files when they are part of the regression input
or adapter baseline.

## Official Golden Registry

The official first-release SMITH/GICForge golden set is machine-readable:

```text
tests/fixtures/golden_corpus/smith_gic_golden.json
```

This registry is the stable gate for molecules that must not drift without an
explicit review. It currently anchors benzene, pyrrole, azulene, the fused PAH
set, norbornane/norbornene/norbornadiene/norcamphor, thujone, ribose, cubane,
ferrocene in D5h and D5d forms, spiro rings, cyclottane and the
formic-acid--water H-bond complex. Each entry records the source file and the
scientific role it protects: ring coordinates, fused/polycyclic behavior,
bridged rings, special metal/ring-center coordinates, H-bond pseudo-bonds,
fragment coordinates, symmetry projectors and Python/Fortran parity.

The explicit form of selected symmetry-adapted coordinates is pinned
separately:

```text
tests/fixtures/golden_corpus/smith_gic_salc_coefficients.json
```

This compact snapshot is the golden test for SALC form.  It stores a stable
hash of every nontrivial SALC/GIC coefficient vector for pyrrole, benzene,
azulene, pyrene, spiro, cubane and ferrocene in the D5h/D5d forms, plus a
small readable subset of representative vectors.  It complements, but does not
replace, the Fortran row-space audit: the row-space audit is the golden test
for rank, Wilson-B span and Python/Fortran equivalence, while the coefficient
snapshot catches unintended changes in the explicit symmetry-coordinate form
used by Gaussian inputs, GF labels and human reports.  Gaussian ReadAllGIC
fixtures are a third gate: they test compatibility of the exported coordinate
text with an external optimizer and subsequent GF/PED analysis from the final
log geometry.

The topology input to these GIC gates is pinned independently in:

```text
tests/fixtures/golden_corpus/matrix_topology_snapshots.json
```

The topology contract is documented in
`docs/architecture/TOPOLOGY_CONTRACT.md`. Topology regressions must be fixed in
ORACLE perception first, not hidden by SMITH-specific graph reconstruction.
The current contract stores an elementary minimum cycle basis, not all simple
cycles; metallocene metal-ring contacts are handled as interaction-center
special coordinates rather than metal-containing topology rings.

Create a compact snapshot from a frozen `xyzin` with:

```bash
matrix gicforge salc-snapshot molecule.xyzin salc_snapshot.json
```

Inputs in the registry are deliberately versioned. Larger generated audit
workdirs, numerical reports and run outputs are not committed; their provenance
belongs in run manifests.

Use this corpus as an input library, not as a second implementation:

1. ORACLE import parses each legacy input into the canonical enriched XYZ.
2. Topology and symmetry are computed once and saved as sections.
3. GICForge generates and freezes the GIC definition.
4. Python and Fortran77 backends are compared against the same frozen contract.
5. GF/PED, SEFit/MORPHEUS, Thermo and anharmonic tools consume the same file
   without rebuilding GICs unless an explicit restart requests it.

Quick inventory:

```bash
source /example/local-workspace/MATRIX/scripts/matrix_env.sh
matrix-gic-corpus-list
```

Numerical Python/Fortran77 parity audit:

```bash
matrix gicforge fortran-audit \
  --root tests/fixtures/test_molecules/molecules \
  --workdir runs/gicforge_fortran_audit
```

The audit preprocesses each selected corpus molecule through ORACLE import,
builds the frozen MATRIX GIC/B matrix, runs the vendored Fortran77 reference
GICForge harness, and compares final rank, row-space rank and Wilson-B row
span. Add `--molecule name.inp` repeatedly to pin a smaller periodic audit set.

Current required gate:

- The default audit set is pyrrole, benzene, pyridine, pyrimidine, naphthalene,
  phenanthrene, anthracene, pyrene, fluorene, azulene, norbornane, norbornene,
  norbornadiene, norcamphor, spiro, acetylene, linear C4S, thujone, ribose,
  cubane, SF6, ferrocene D5h, ferrocene D5d, the no-H-bond proline/glycine
  probe and cyclottane.
- The default audit is tied to the golden registry roles. Every entry tagged
  `fused_ring`, `bridged_ring`, `spiro_ring` or `python_fortran_parity` must
  remain in `DEFAULT_FORTRAN_AUDIT_MOLECULES` unless the registry is explicitly
  reviewed.
- This row-space gate must pass with matching final rank, matching row-space rank,
  Wilson-B row-space residual below the audit tolerance and normalized SALC
  coefficient vectors. The finite point-group projector must be active for
  every non-`C1`, non-linear molecule in the gate.
- The audit summary reports projector status, symmetry block counts, mixed
  symmetry-family counts, total-symmetric GIC counts, nontrivial SALC
  coefficient counts and the largest SALC coefficient normalization residual.
  Exact coefficient-vector comparison with the executable Fortran reference remains separate
  from the row-space audit because the strict Fortran backend does not yet emit
  projector coefficients in a stable machine-readable form.
- Pyrrole is an explicit regression: point group `C2v`, rank 24, retained ring
  coordinates, and symmetrized `A2RPck001`/`B1RPck001`; ring puckering and
  out-of-plane coordinates must not appear in the totally symmetric block.
  The Gaussian ReadAllGIC fixture is also an integration regression: post-run
  analysis starts from the optimized Gaussian log geometry, SMITH rebuilds the
  frozen symmetrized GIC schema, the log Hessian is promoted to `xyzin`, GF/PED
  runs with strict symmetry blocks, the sorted MATRIX frequencies reproduce the
  Gaussian log frequencies within printed-log precision, and each PED column is
  confined to the mode irrep. Any measurable \(F/G\) coupling between different
  irreps is a failure of the coordinate/symmetry contract, not an allowed
  fallback.
- Fused PAHs are explicit regressions: naphthalene, phenanthrene, anthracene,
  pyrene and fluorene must retain protected ring `RDef`/`RPck` sources, keep
  `BtFl` bridge coordinates when present, and export fused ring puckerings as
  `RPck` rather than polar `QPck`/`PhiP` functionals.
- Non-benzenoid and bridged rings are explicit regressions: azulene must keep a
  `BtFl` bridge and point-group projector symmetry, while norbornane,
  norbornene, norbornadiene and norcamphor must retain the shared-cycle `RDef`
  and `RPck` source spaces without falling back in the Fortran harness.
- Spiro rings are an explicit regression: `spiro.inp` must detect point group
  `D2`, build the `Spir` inter-ring angle block around the shared atom,
  retain all six `RPck` ring components, and close the point-group projector
  without falling back to local SALCs.
- Linear molecules are explicit regressions: `c2h2.inp` and `c4s.inp` must run
  the Fortran reference harness through the `ECKART` path so that it sets its
  linear-top flag and retains the physical `3N-5` rank with both components of
  each linear bend.
- Thujone is an explicit regression for a larger nonaromatic bridged aliphatic
  molecule: `thujone.inp` must keep the Fortran-reference-equivalent final rank 75 and
  Wilson-B row space.
- Ribose is an explicit regression for a flexible oxygenated sugar ring:
  `ribose.inp` must keep the Fortran-reference-equivalent final rank 51, preserve the
  ring `RDef`/`RPck` source spaces, derive active polar `QPck`/`PhiP`
  functionals from complete `RPck` pairs when G16 protection is disabled, and
  match the Wilson-B row space. G16 export returns to active linear `RPck` rows.
- Cubane is an explicit high-symmetry regression: `cubane.inp` must detect
  point group `Oh`, keep the Fortran-reference-equivalent final rank 42, use the full
  point-group projector, keep `BUTTERFLY` and `CYCLIC_BEND` as separate
  homogeneous blocks, and preserve Wilson-B rank 42 after symmetrization.
- Ferrocene is an explicit metal-center projector regression. Eclipsed
  `ferrocene.inp` and staggered `ferrocene_staggered.inp` are part of the
  Python/Fortran parity audit: they must detect `D5h` and `D5d`, respectively,
  keep the full point-group projector active, preserve Wilson-B rank 57 and
  match the Fortran Wilson-B row space.
- Cyclottane is an explicit large noncondensed ring regression:
  `cyclottane.inp` must detect point group `D2`, keep the Fortran-reference-equivalent
  final rank 66, use the full point-group projector, preserve five
  `RDef`/`RPck` components, derive `QPck`/`PhiP` for every complete compatible
  pair and retain the odd unpaired `RPck` component directly.

Full-corpus status from the 127 imported `.inp` files is not yet a release
gate. The current broad audit separates:

- passing cases;
- input/backend errors that must be fixed in ORACLE import, topology or legacy harness
  normalization before they can be used as GIC parity tests;
- real GIC parity mismatches.

Open GIC parity triage:

- `biphenylene.inp`: nonredundant rank and B span match reference, but the D2h
  point-group projector falls back because the generated RPck candidate space
  is not closed under all D2h operations.
- `9cyanophenantrene.inp` and `cyanopyridine.inp`: rank matches, but residual
  differences in the Python nonredundant ring-puckering space still require
  review after restoring Fortran-reference-equivalent `QPck/PhiP` export selection.
- The remaining residual-only cases near the tolerance boundary must be
  reviewed after the structural mismatches above are fixed.
