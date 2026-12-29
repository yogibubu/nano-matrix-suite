# ORACLE: separate bulk and ligand coordination

## Scientific contract

`matrix.oracle.metal-coordination.v1` adds two explicit observables to ORACLE:

- `ContinuousGraph.metal_coordination_numbers` and `AtomicSynthons.cna_metal(i)`
  count metal–metal neighbours using a bulk reference.
- `ContinuousGraph.metal_ligand_coordination_numbers` and
  `AtomicSynthons.cna_metal_ligand(i)` count metal–nonmetal contacts using a
  chemical pair reference. The latter is reported at both ends of a contact.

Neither channel is added to the other or substituted into legacy `cna()`.
Existing graph thresholds, calibrated radii, Pauling/Mayer orders, charges,
strain and Zeff are unchanged. This separation is intentional: bulk counts
are not covalent valences. Nonmetal-only structures have exactly zero new
channels, without a new pair search. Metal detection and channel evaluation
are automatic during ordinary graph construction; the graph and its synthons
share one cached result. Ordinary ORACLE analysis writes a separate
`#METAL_COORDINATION` section, with per-atom counts and reference provenance,
without new input options or changes to the existing `#SYNTHONS` schema.
Text topology reports label both channels and
retain the legacy CNA explicitly. Missing bulk data are reported as unavailable,
not as zero coordination or a guessed covalent-radius reference.

## References and physical support

The scientific owner is
`matrix_chem.topology.metal_coordination.calculate_metal_coordination`.
Every pair reference contains its plateau boundary, support boundary and source.
Lengths are in angstrom; radial jets have units 1, angstrom^-1 and angstrom^-2.
The result exports all references, pair channels and jets through `to_dict()`.

Built-in homometallic references use the existing Gupta-owner conventions:

| Element | Phase | First shell / Å | Second shell / Å | Source |
|---|---|---:|---:|---|
| Ag | fcc | 2.89 | sqrt(2) × 2.89 | Cleri–Rosato, Phys. Rev. B 48, 22 (1993), DOI 10.1103/PhysRevB.48.22 |
| Au | fcc | 2.88 | sqrt(2) × 2.88 | Rogan et al., J. Phys.: Condens. Matter 21, 084209 (2009), DOI 10.1088/0953-8984/21/8/084209; same rounded length as the existing Gupta owner |

These are model-reference distances, not a claim about all temperatures or
crystal phases. Additional elements/phases require a sourced
`BulkCoordinationReference`. Unlike-metal pairs require an explicit
`CoordinationReference`: there is no silent arithmetic mixing rule.
The general API accepts both bulk and pair overrides, including in
`build_topology_objects(..., metal_bulk_references=..., metal_pair_references=...)`.
A different phase must be passed explicitly rather than inferred from one
finite cluster.

For bulk first/second shell distances d1 and d2, the weight is one up to
`r_on = 1.05*d1` and zero at and beyond `r_off = (d1+d2)/2`.
The plateau and midpoint margins define the new descriptor, not the cited
potential parameters. Input validation requires an interval with positive
width. Between these boundaries, t=(R-r_on)/(r_off-r_on) and

```
w  = (1-t)^3 (1+3t+6t^2)
w' = -30 t^2 (1-t)^2 / (r_off-r_on)
w''= -60 t(1-t)(1-2t) / (r_off-r_on)^2
```

This is the existing quintic plateau form used by Gupta angular terms, in a
nonnegative factorization. It gives unit first-shell and zero second-shell
weights for the ideal fcc reference. Value and first two derivatives vanish
at the support boundary: candidate screening does not truncate a finite tail.
Ag's new support extends to approximately 3.489 Å and is independent of the
old covalent cutoff 3.470 Å.

Metal–ligand pair overrides take precedence. When none is supplied, the
**explicitly labelled covalent-radius fallback** uses Mantina–Truhlar radii:
`r_on = 1.05*(ri+rj)` and `r_off = (4/3)*(ri+rj)`. This is a declared contact
model, not experimental pair data and not a bulk-metal distance. Its provenance
is retained in each exported reference. In particular it does not change the
existing organic CNA or nonbonded exclusion weights.

The legacy descriptor comment now explicitly distinguishes its historical
proposed relative erf formula from the actual dimensional erf formula used by
graphs and calibrated synthons. The scaled exclusion weights in
`continuous_nonbonded` are also labelled as a different quantity. No legacy
formula or numerical parameter was changed.

## Existing owners reused

Before implementation, the previous procedure was executed in the read-only
CNA audit: Python/native comparisons, real MPS screening, organic/Ag geometries
and three existing tests. The organic baseline in
`verification/oracle_metal_coordination_20261230/organic_reference.json` freezes
those pre-change results.

The implementation reuses `topology.metals` for periodic-table roles,
`SpatialRegions` for local pair enumeration, `gpu_perception` for accelerated
screening and CPU float64 certification, `matrix_numerics.resolve_native_backend`
for backend selection, and the existing topology/synthon pipeline. It introduces
no fitting, geometry optimization or new electronic calculations.
The existing private Gupta switch belongs to a downstream package; importing it
from `matrix-chem` would reverse the dependency. The new chemical owner therefore
uses that same analytic quintic form locally, with a direct compatibility test.

The new native entry point evaluates just the same compact-switch jets from
Python-supplied distances and boundaries. It contains no independent reference
table, mixed-pair rule or cutoff. Accumulation order is shared with Python.
GPU remains a screening accelerator, not a different coordination definition.
The shared cached result and its provider remain pickle-safe for existing
worker workflows, before and after the first access.

Old installed extensions can fall back to Python through the existing backend
policy; strict compiled requests require the new native entry point.

## Use

```python
from matrix_chem.topology.pipeline import build_topology_objects
from matrix_chem import CoordinationReference

cg, dg, rings, synthons, aromaticity = build_topology_objects(
    coordinates_angstrom, atomic_numbers,
    metal_pair_references={
        (7, 47): CoordinationReference(2.2, 2.8, "user-supplied Ag-N contact model")
    },
)
legacy_cna = synthons.cna(0)
bulk_count = synthons.cna_metal(0)
ligand_count = synthons.cna_metal_ligand(0)
record = cg.metal_coordination.to_dict()
```

The example Ag–N interval illustrates explicit configuration; it is not a new
recommended experimental reference. Coordinates are Cartesian and finite.
No periodic boundary condition is implicitly assumed. Bulk/slab tests use
replicated coordinates with a central observation site.

## Qualification

Numerical work and native compilation use isolated candidates on Oracle
(`oracle.sns.it`, Linux x86_64) and Mac Studio
(`Mac-2.homenet.telecomitalia.it`, Darwin arm64). Operative installations are
not overwritten. Baseline fixture provenance and final evidence are retained
under `verification/oracle_metal_coordination_20261230/`.

The tests cover independent fcc bulk/111 counts, frozen Ag8/Ag20 first-shell
degrees, all saved organic descriptors, graph and bond-order invariance,
explicit unlike-metal and ligand references, missing-reference rejection,
analytic radial derivatives and C2 boundaries, geometry/permutation invariance,
native malformed-input rejection and real MPS/compiled/Python parity.

### Final results

- Oracle: **95 passed, 1 skipped** (the hardware-specific MPS test).
- Mac Studio: **96 passed**, including the real MPS path.
- Independently known central counts: Ag fcc bulk **12**, Ag(111) **9**.
- Frozen Ag8 counts: **3, 6, 5, 5, 4, 5, 5, 3**; Ag20 Td:
  **four sites with 3, twelve with 6, four with 9**.
- Python/native maximum switch-weight difference: **2.22e-16**; first and
  second radial derivative differences: **0** on the recorded grid.
- MPS/compiled versus CPU/Python on 300 mixed Ag/C/N/O atoms: same pairs;
  maximum metal-metal difference **8.88e-16**, metal-ligand **3.55e-15**.
- Saved organic CNA, graph edges, radii, full BO matrices, synthon signatures
  and all recorded descriptor features pass the pre-change baseline checks.
- Automatic behaviour is tested through `matrix_oracle.analyze_structure`
  with an ordinary XYZ input and no additional options. It exports
  `#METAL_COORDINATION` with counts and sources. Stale metal sections are
  removed if the geometry becomes nonmetal-only.
- Source SHA256 values recorded on both hosts match the final local chemistry
  sources exactly. Static unused-name checks and `git diff --check` pass.

The tests also cover pickle transport of graphs/synthons, malformed native
inputs, explicit missing-reference status and the existing downstream
synthon/nonbonded tests. Reference lookup is automatic for registered models;
an unregistered bulk pair is marked `STATUS MISSING_REFERENCE` rather than
silently inferred. The standard organic and synthon schemas are unchanged.
