# SERAPH for nano-Matrix

**SERAPH — Solvent Environment Reconstruction by Adaptive Placement and
Handoff** is a reproducible workflow profile over existing nano-Matrix owners.
It validates an experiment request, orders the established tools, freezes
their intermediate artifacts, and records provenance.

SERAPH is not a sampler, energy backend, optimizer, clustering engine, or
second implementation of intermolecular search. SENTINEL alone owns GA/MC
exploration, feasibility and the Pareto archive; CYPHER owns clustering and
representative selection; LINK owns energies and geometry optimization; ZAFF
owns analytic NPBC potentials and ellipsoidal CPCM; ARCHITECT owns solvent
packing, cavity carving and density compensation; MIFUNE owns MD. SERAPH only
coordinates their handoffs. It also retains surface-request preparation for
ZAFF's one-sided interfacial CPCM model.

Two incompatible molecular environment models are explicit.
`GasPhaseClusterModel` requests energy-only SENTINEL exploration and a distant
ZAFF anti-dissociation wall, with no CPCM or first-shell fitness/constraint.
`SolutionFirstShellModel` requests ZAFF ellipsoidal CPCM/confinement plus the
registered solvent-chain and solute-coverage Pareto coordinates and shell
threshold. Surface/interface work is a third route: SENTINEL samples distinct
surface sites and adsorbate poses inside the existing ZAFF half-ellipsoidal
domain.

The physical model and the final ensemble policy are independent choices.
`EnsembleRetentionPolicy` supports thermodynamic, Pareto-experimental, and
hybrid selection after common LINK optimization and permutation-aware CYPHER
reduction. Thus a gas-phase rotational-spectroscopy profile may use atomic and
ring-centred hydrogen-bond descriptors as soft SENTINEL objectives and preserve
experimentally distinguishable motifs in the final pool, without turning those
descriptors into energy terms or imposing the solution first-shell constraint.

## Canonical routes

| Goal | Existing nano-Matrix route | SERAPH role |
| --- | --- | --- |
| Microsolvation minima or a few solvent molecules | SENTINEL LHS/Haar GA → CYPHER starts → LINK → CYPHER minima | Freeze the experiment profile and handoffs |
| Simultaneous first-shell search | SENTINEL constrained Pareto → CYPHER starts → LINK → CYPHER minima | Declare boundary, structural fitness/constraints, and ensemble-retention policy |
| Finite outer shell from a resident library/lattice | ARCHITECT → ZAFF → SENTINEL or MIFUNE → CYPHER | Freeze the composite-solute and density handoff |
| Solvent cavity and density equilibration | ARCHITECT → SENTINEL MC or MIFUNE MD → ZAFF → CYPHER | Validate and record the route |
| Hybrid cavity/first-shell search | SENTINEL → CYPHER → LINK; then ARCHITECT → ZAFF/MIFUNE | Order the first-shell and outer-solvent stages |
| Solid surface/interface | ZAFF half ellipsoid → SENTINEL site/pose search → LINK → CYPHER | Surface-request and handoff preparation |

All paths are NPBC. ARCHITECT already removes whole clashing solvent molecules
while constructing the solute cavity and iterates the parent lattice to
compensate the finite-shell density. SENTINEL MC or MIFUNE MD then performs
warm-up/equilibration. When UvdW calibration is requested, ARCHITECT freezes
the calibrated ZAFF field before production. SERAPH does not repeat any of
these operations.

Mixed rigid-solvent compositions are represented by
`MixedRigidPoseSpace` in `matrix_seraph.mixtures`. Each expanded component
keeps its own element order, rigid geometry, charge vector, and six independent
translation/rotation variables. A water--ammonia composition therefore has
twelve independent pose variables; the fragments are not padded into a common
template or merged into one rigid body. The same component list is handed to
SENTINEL/ZAFF and to the network descriptors, so solute--water,
solute--ammonia, and water--ammonia contacts remain distinct graph edges.

The Python `growth`, `stochastic`, `carving`, `hybrid`, and mixture APIs remain
available for artifact and caller compatibility, but KEYMAKER does not select
them for new work. Their former scientific jobs are already owned by
ARCHITECT, SENTINEL/MIFUNE, ZAFF, LINK, and CYPHER; new SERAPH workflows call
those owners rather than reimplementing them.

## Capabilities retained by the compatibility API

- resident TIP3P-FB water and GLOB/GAFF2/CM5 organic solvents;
- arbitrary custom XYZ solvents, including charge and multiplicity;
- CM5-guided switched electrostatics rather than EEQ-only placement;
- deterministic seeds or explicitly randomized, recorded seeds;
- `quick`, `normal`, and `complete` search qualities;
- fixed solute, selected fixed atoms, or a caller-supplied relaxation hook;
- continuum or vacuum construction;
- adaptive ellipsoidal construction wall;
- exact count, radius, energy-plateau, and surface-coverage termination;
- top-down and hybrid construction;
- cell-list local scoring with bounded trajectory memory for large droplets;
- selectable ZAFF electrostatics: Gaussian charge penetration or frozen
  point charges without penetration; the latter retains the Laplace FMM above
  the normal ZAFF threshold;
- selectable analytic or squared-distance lookup evaluation for the Gaussian
  `erf(beta*r)/r` kernel and undamped Exp-PE radial term; short-range lookups are
  applied after the existing non-bonded pair-list selection;
- vectorized candidate generation and compiled parallel CPU scoring/carving;
- optional NVIDIA CUDA and Apple MPS candidate batches, checked against the
  compiled float64 CPU reference with an audited fallback;
- provider-neutral electronic calculations through any nano-Matrix backend or
  an external command implementing the common evaluator/relaxer contract;
- stepwise energies, radius, coverage, hydrogen bonds, wall changes, XYZ
  trajectory, JSON diagnostics, and versioned handoff.

Candidate ranking also includes a compact C3 overlap penalty based on scaled
van der Waals contacts. It is exactly zero outside its finite support and is a
construction guard only: it never changes the continuous ZAFF production
Hamiltonian reported for an accepted structure.

## Compatibility CLI

```bash
matrix-seraph solute.xyz water --count 20 --mode growth
matrix-seraph solute.xyz water --count 80 --mode growth \
  --compute-backend auto --workers 8 --electronic-backend orca
matrix-seraph solute.xyz methanol --radius 15 --mode stochastic --droplet
matrix-seraph solute.xyz water --count 200 --mode carving \
  --bulk-solvent equilibrated-water.xyz
matrix-seraph solute.xyz water --count 200 --mode hybrid \
  --bulk-solvent equilibrated-water.xyz --repair-first-shell
```

The second positional argument is either a custom XYZ file or a resident
nano-Matrix solvent name. New KEYMAKER workflows expose only the canonical
routes above.

The internal `matrix-seraph` distribution name is retained for compatibility.
Use `python tools/benchmarks/benchmark_seraph.py` from the monorepo to measure warm
candidate throughput and inspect the selected device, precision, worker count,
and accelerator-validation record.

Python backends implement `ElectronicBackend.relax(request)`. Code-specific
wrappers can instead use `ExternalCommandBackend`, which sends a versioned JSON
request on standard input and accepts normalized JSON coordinates and optional
energy on standard output. The command is executed directly without a shell.
SERAPH fails closed if relaxation is requested without an active adapter.
