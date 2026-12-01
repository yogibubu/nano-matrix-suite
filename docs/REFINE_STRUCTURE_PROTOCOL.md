# KEYMAKER — Refine structure

`refine structure` is a KEYMAKER presentation workflow over scientific
operations owned by ORACLE, SMITH, ARCHITECT, ZAFF and LINK. It accepts SMILES
or XYZ and does not implement chemistry in the orchestrator.

The workflow exposes two distinct scientific models. **Geometry-from-fragments**
accepts SMILES/ordinary XYZ and constructs a baseline from coherent LCB26/L2
fragments, local transfer and Wilson-B closure. It can be requested in
`INITIAL-L1` mode: the L2 fragment geometry is then only a structural prior
for a starting geometry that will be optimized at QM L1 for a new molecule;
it is not labelled as an L2 result. TANK is the public name of the LCB26 donor
search and assembly layer: it proposes L2-family geometry donors first and
considers L1 geometry-only donors only when the L2 pool cannot complete the
assembly. L1 records never provide CM5/Mayer values. ZAFF-fast may subsequently relax only
permitted soft exocyclic SONICs. **L1-to-PL1 refinement** accepts an already
available, optimized L1 geometry and applies CV, VAL and HBond to that
geometry. It does not rebuild the molecule from fragments or replace L1 by L2.

## Fixed L1 electronic keyword

The L1 optimization keyword is fixed and must not be rewritten by the caller:

```text
backend: GDV
method:  revDSDPBEP86D3
basis:   3F12- (MATRIX 3F12red.gbs, embedded as Gen)
route:   #p revDSDPBEP86D3 Gen Pseudo=Read Opt=CalcHFFC output=pickett
```

The `D3` suffix is part of the native GDV method keyword. `D3BJ` is not an L1
keyword and must never be used for L1; it belongs only to the separate L0
`B3LYP ... EmpiricalDispersion=GD3BJ` path. The descriptive label
`revDSD-PBEP86-D3BJ/3F12-` must therefore not be copied into a GDV route.
When `3F12red.gbs` is present, MATRIX must emit `Gen` and must preserve the
packaged basis file, including its ECP section. No method, dispersion or basis
substitution is permitted. `Opt=CalcHFFC` is mandatory for this native-GDV L1
optimization and must not be omitted. Native GDV internal coordinates are used;
`ReadAllGIC`, SONIC/LINK coordinates, CM5 populations and Hirshfeld population
keywords are not part of this L1 optimization deck.

The geometry-from-fragments workflow is:

1. SWITCH establishes the immutable constitution for SMILES; XYZ preserves its
   supplied atom order.
2. ORACLE executes `INITIAL_STRUCTURE_PROTOCOL.md`: compatible complete-ring
   transfer when available, otherwise an explicit audited local-LCB26 fallback,
   followed by local atom/bond/angle selection and weighted Wilson-B
   reconstruction with topology gates. The local Gaussian selector keeps the
   existing compatibility tier, removes symmetry-duplicate occurrences, and
   applies a bounded median/Huber reweighting only to isolated geometric
   outliers. Its audit records the effective donor count, dispersion and any
   robust reweighting; it never broadens the donor search silently.
3. SMITH builds the SONIC definition once and owns the endocyclic/exocyclic
   classification. Mayer orders select the soft members of SMITH's exocyclic
   `TORSION` family; LINK relaxes only those coordinates with ZAFF-fast and
   freezes every other SONIC.
4. If the Cartesian geometry changes, ORACLE repeats paired L0 CM5/Mayer on
   that final geometry. ARCHITECT recalculates synthons and builds ZAFF0 without
   reopening the geometry. Systems above 60 heavy atoms use validated
   overlapping L0 population fragments instead.
5. The JSON report records every LCB26 fragment, transfer reliability,
   frozen-SONIC identity, population provenance, final rotational constants
   and the initial-protocol revision.
6. A cached result is reusable only when source, LCB26 index, options and
   protocol revision all match.

The same rule is used by ARCHITECT for ZAFF-fast/ZAFF0 synthon parameters:
whole-environment similarity and local synthon distance provide the Gaussian
weights, while the robust stage suppresses isolated values without ML. A
single-donor or sparse transfer remains provisional and is explicitly marked
for QM/Hessian validation.

The whole-molecule threshold is scientific, not hardware-dependent. Up to 60
heavy atoms ORACLE issues the same PBE0/def2-TZVP L0 CM5/Mayer request through
the portable PySCF CPU backend on macOS ARM64 and Linux/x86_64. Thread count is
only an execution resource and cannot alter the method, basis, population
contract or cutoff. Above the threshold, Keymaker requires the ORACLE-owned
validated overlapping-fragment result and never silently downgrades the
calculation.

Declared-level exceptions are inherited unchanged: `L1` applies the calibrated
L1→PL1 correction;
`L2 valence only` and `PL2 valence only` apply only CV.

The calibrated PL1 geometry correction is built from paired reference records.
LCB26 L0/L2 supplies the stable CM5 charges and Mayer orders; the separate L1
geometry store supplies converged rDSD-PBEP86-D3/D4/3F12 structures. For each
atom-mapped L1/L2 pair, ORACLE records the primitive-coordinate delta
`Δ(L1−L2)` (bond, angle and allowed torsion components), with L2 as the
reference. For a new declared-L1 structure, the second model applies the
local Gaussian transfer of the calibrated CV/VAL/HBond corrections to that L1
geometry to produce PL1. L1 CM5/Mayer values are neither required nor imported.
Sparse or extrapolative delta transfers remain provisional and are reported
for QM validation. The geometry-from-fragments model never consumes these
deltas automatically.

The correction layers remain distinct. `CV` is the existing
method-independent core-valence correction and is not refitted from the L1
archive. The former `conj` layer is named `VAL` in the protocol (the legacy
`BL1_CONJUGATION` identifier remains accepted): it keeps its current
order-aware functional form, while its parameters may be reoptimized from
the paired L1/L2 delta database. `HBond` likewise keeps its current
recognition and functional form; only its parameters may be recalibrated from
the paired geometries.

```text
keymaker --refine-structure --refine-smiles 'NCC(=O)O' \
  --refine-lcb26-root data/lcb26 --refine-output refined.xyz \
  --charge 0 --multiplicity 1 --refine-threads 4 --json
```

The returned report and web panel refer to the final post-ZAFF-fast geometry:
they include the final rotational constants, ZAFF0 artifact, population mode,
active soft-exocyclic SONICs and owner provenance. Keymaker contains no
population, coordinate, optimization or force-field algorithm.
