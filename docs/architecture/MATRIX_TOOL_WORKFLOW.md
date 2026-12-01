# nano-Matrix tool workflow

This note summarizes how nano-Matrix tools should be used together. It is a workflow
map, not an implementation plan: each tool owns one scientific function and
passes normalized `xyzin` state to the next tool.

## Tool sequence

```text
External sources
  Gaussian / Molpro / MRCC / ORCA / XYZ / Z-matrix / SMILES / databases
        |
        v
ORACLE import adapters
  normalized molecular state
        |
        v
ORACLE perception
  topology, symmetry, atom equivalence, synthons, redundant PIC/B source
        |
        v
SMITH
  frozen SONIC and symmetry-Cartesian models derived from ORACLE PIC/B
        |
        +-------------------+-------------------+-------------------+
        |                   |                   |                   |
        v                   v                   v                   v
TRINITY              LINK                MORPHEUS / SEFit     ROVIB / THERMO
GF, curvature        optimization,       semiexperimental     rotational,
scaling, DVR,        relaxed scans       geometry refinement  vibrational and
VPT2/VCI             and PES fitting                          thermochemical
                                                               post-processing

KEYMAKER is the nano-Matrix GUI/orchestrator around these services; it does not
own separate scientific kernels.
```

The sequence is logical rather than host-bound. Before allocating any step,
Keymaker maps its owner label to the canonical package/capability registry and
filters fresh node snapshots by package, program, native backend, resources,
operating system and architecture. A single workflow may therefore keep local
interactive steps on the workstation, run eT or another installed provider on
ORACLE Linux and use an ARM64-native service on MAC-STUDIO. All nodes execute
the same MATRIX commit through their explicitly configured checkout,
virtualenv and machine-local program profile; compiled artifacts remain local
to their `(OS, architecture, Python ABI)` tuple.

## Ordered use

| Step | Tool | Acronym / expansion | Function | Output for next tools |
| --- | --- | --- | --- | --- |
| 1 | ORACLE import adapters | Functional role | Imports external data and writes normalized `xyzin` state. Current command names `matrix link preprocess` and `matrix babel` are compatibility aliases. | `#SOURCE`, `#BASIC`, plus promoted QM sections when available. |
| 2 | ORACLE perception | Operator for Recognition, Atom-typing and Continuous Local Equivalence | Performs topology, ring, symmetry, atom-equivalence and synthon perception and constructs the redundant primitive/Wilson-B source. | `#SYMMETRY`, `#TOPOLOGY`, `#SYNTHONS`, `#PRIMITIVES`. |
| 3 | QM adapters | Functional group name | Promote Gaussian, Molpro, MRCC and ORCA results into shared MATRIX sections. | `#CARTESIAN_HESSIAN`, `#NORMAL_MODES`, `#QFF`, `#ROTATIONAL`, `#VIBRATIONAL`, `#PROPERTIES`, etc. |
| 4 | SMITH | Symmetry-Mapped Internal-coordinate Template Handler | Consumes ORACLE PIC/B and builds frozen SONIC/SYCART models, including the transformed SONIC Wilson rows. | `#GIC`, `#SYCART`. |
| 5a | ARCHITECT / ZAFF | Automated Refinement of Charges, Hessians, Internal coordinates, Torsions, Equilibria, and Coupled Terms / Zoomable Asymptotically-Correct Force Field | Constructs the nested ZAFF force-field hierarchy and supplies analytic E/G/H to LINK or SENTINEL. | `matrix.zaff.force_field.v1`; `*.zaff.json`; E/G/H evaluations. |
| 5b | TRINITY GF/PED and intensities | Wilson GF / potential-energy distribution | Performs harmonic internal-coordinate analysis from SONIC coordinates and Hessians; contracts ARCHITECT dipole/property surfaces for IR intensities. | `#GF_PED`; PED reports, CSV tables and `matrix.trinity.ir_intensity.v1`. |
| 5c | MORPHEUS / SEFit | Semi-experimental fit | Refines equilibrium structures from isotopologue/rotational data using frozen coordinates or SYCART. | `#MORPHEUS`; refined geometry, diagnostics and uncertainty reports. |
| 5d | SENTINEL sampling | Symmetry-adapted Evolutionary Navigation Through Internal-coordinate Nonlinear Energy Landscapes | Selects sequential scan points, genetic populations or Monte Carlo chains; LINK realizes and evaluates them. Hydrogen-bond and related interaction objectives remain continuous Pareto descriptors. | LINK--SENTINEL v1 point stream and restartable sampling state. |
| 5r | RAMA reaction-path ensemble | Reaction-path Analysis and Mapping Architecture | Starts from a minima ensemble, ranks candidate connections and builds a coherent SONIC path basis around the existing SENTINEL/SMITH/LINK contracts; it does not duplicate GA, coordinate realization or TS validation. | `matrix.rama.reaction_path_ensemble.v1`; CYPHER handoff. |
| 5i | CYPHER ensemble reduction | Clustering and dYnamical PHase-space Ensemble Reduction | Performs the first analysis step on every sampler archive and after each optimization level: permutation-aware all-atom RMSD reduction followed by sampler-neutral phase-space clustering and medoid selection. It infers equivalent terminal atoms and identical fragments without a hard hydrogen-bond topology switch. | Structural families, retained populations, Pareto/extreme representatives and medoids. |
| 5s | SERAPH | Solvent Environment Reconstruction by Adaptive Placement and Handoff | Prepares finite solid surfaces/interfaces for adsorption and diffusion studies. | Surface geometries, diagnostics and handoff to ZAFF/SENTINEL/LINK/CYPHER. |
| 5e | LINK optimizer | Level-aware Internal-coordinate Network for Kinetics and optimization | Runs minimum, constrained or transition-state optimization and supplies realized Cartesian E/G/H records. | `#LINK`; trajectories, optimizer Hessians and stationary-point diagnostics. |
| 5f | TRINITY anharmonic fields / VPT2 / VCI | Vibrational perturbation theory / vibrational configuration interaction | Constructs molecular QFF/PES fields from direct QM derivatives or an ARCHITECT/ZAFF evaluator, then computes anharmonic states. | `#QFF`, `#VPT2_VCI`; field provenance, levels, assignments and diagnostics. |
| 5g | TRINITY DVR | Discrete variable representation | Solves scan/grid problems for large-amplitude coordinates. | `#DVR`; levels and wavefunctions. |
| 5h | ROVIB | Rotational-vibrational utilities | Computes rotational, vibrational and rovibrational compatibility quantities. | `#CORIOLIS`, `#QCENT`, `#ROTATIONAL_SPECTRUM`, reports. |
| 6 | THERMO | Thermochemistry | Computes thermochemical functions from normalized molecular, rotational and vibrational data. | `#THERMO`. |
| UI | KEYMAKER | Suite-level user interface | Launches guided workflows and independent ORACLE, SMITH, LINK, MORPHEUS and TRINITY windows and displays shared project state. | No scientific ownership; calls package services. |

## Standard workflow patterns

### Structure refinement

```text
ORACLE import -> ORACLE perception -> QM adapters -> SMITH -> MORPHEUS -> ROVIB -> THERMO
```

Use this when the target is a semi-experimental or composite equilibrium
structure with spectroscopic observables and uncertainty diagnostics.

### Harmonic interpretation

```text
ORACLE import -> ORACLE perception -> QM adapters -> SMITH -> TRINITY GF/PED
```

Use this when the target is an internal-coordinate interpretation of a Cartesian
Hessian, including PED and mode assignment.

### ZAFF force-field construction

```text
ORACLE import -> ORACLE perception -> QM adapters -> SMITH -> ARCHITECT -> ZAFF
                                                                    |
                                                                    +-> LINK / SENTINEL
```

### Explicit-solvent construction and sampling

```text
few molecules/minima:  SENTINEL LHS/Haar GA -> LINK -> CYPHER

library/lattice shell: ARCHITECT -> ZAFF -> SENTINEL/MIFUNE -> CYPHER

solvent cavity:        ARCHITECT cavity+density -> SENTINEL MC / MIFUNE MD
                                                -> ARCHITECT/ZAFF freeze
                                                -> CYPHER/LINK

solid/interface:       solid -> SERAPH preparation -> ZAFF interfacial CPCM
                                                   -> LINK/SENTINEL -> CYPHER
```

All routes are NPBC. ARCHITECT already removes whole clashing solvent
molecules and compensates density during finite-shell construction.
SENTINEL/MIFUNE then equilibrates the environment; ARCHITECT freezes any
warm-up-calibrated ZAFF field before production. SERAPH does not participate
in this path. Its solvent-construction APIs are compatibility-only.

Use this when the target is a zoomable MM backend. ARCHITECT increases atom and
parameter-class resolution, retained couplings, hybrid PIC/SONIC richness and
accuracy-ladder content only when the common-geometry Cartesian observables
justify the additional parameters. Its first compiler builds PIC and SONIC
Pareto families against the same projected Cartesian Hessian spectrum and
selects the family requiring fewer independent diagonal terms plus couplings at
the strictest common error target. PIC redundancy is therefore charged in the
parameter count rather than ignored. SONICs use only center/ring-local SALCs;
global point-group projection is forbidden here because it would create an
artificially delocalized force-field basis.

### Anharmonic spectroscopy

```text
ORACLE import -> ORACLE perception -> QM adapters -> TRINITY VPT2 / VCI
```

Use this when a QFF is already available from a QM adapter. SMITH/SONIC is
optional unless the workflow needs internal-coordinate interpretation or additional
coordinate constraints.

### Fitted PES to anharmonic analysis

```text
ORACLE import -> ORACLE perception -> SMITH -> SENTINEL/LINK sampling -> TRINITY QFF -> VPT2 / VCI
```

Use this for genuinely multidimensional vibrational surface fitting: TRINITY
defines the required field, SENTINEL schedules its points, LINK realizes and
evaluates them, and TRINITY fits the QFF or normal-coordinate representation.
As an alternative to direct QM evaluations, TRINITY may sample a compiled
ZAFF E/G/H field through the common resident-backend API. ARCHITECT is invoked
only when the field must first be constructed or refitted.
Monodimensional probes are covered by DVR-style scan/grid logic and are not the
basis for LINK PES.

### Large-amplitude scans

```text
ORACLE import -> ORACLE perception -> SMITH -> SENTINEL/LINK scan -> TRINITY DVR
```

Use this when the primary object is a one-dimensional or low-dimensional scan
and the result should be DVR levels and wavefunctions rather than a global
polynomial force field.

### External optimization

```text
ORACLE import -> ORACLE perception -> SMITH -> LINK optimizer
```

Use this for energy/gradient composite optimizations. LINK owns active-variable
projection, SONIC-to-Cartesian realization and the electronic-calculator
profiles; an external controller may select the next point through the frozen
LINK-SENTINEL v1 protocol.

### External coordinate scans and finite differences

```text
ORACLE import -> ORACLE perception -> SMITH -> SENTINEL scan -> LINK realization/E/G/H -> GF / optimizer / TRINITY QFF / DVR
```

Use this when MATRIX must move along a frozen SONIC coordinate, a stored normal
mode or an explicit Cartesian direction. SENTINEL owns the sequence or grid;
LINK runs external single-point
energy/gradient/Hessian calculations, and reconstruct local derivatives by
finite differences.  The implementation lives in `matrix-trinity` while LINK is
still a compatibility layer, but the ownership is LINK: GF and other tools
consume the acquired derivatives rather than owning scan execution or external
output parsing.
The Gaussian, ORCA, Molpro, MRCC and CFOUR adapters can be used as external
evaluators: MATRIX writes plain Cartesian force inputs and promotes the
resulting energies and Cartesian gradients into the same LINK point-result
schema.  Gradient finite differences also persist second gradient derivatives,
which GF can project and save as semidiagonal cubic \(F_{jii}\) constants for
later VPT2/QFF consumers.

## Ownership rules

- ORACLE import adapters own import/normalization, not later analysis.
- ORACLE perception owns topology, symmetry, atom equivalence, synthons and the
  redundant primitive/Wilson-B source.
- QM adapters own file-format parsing, not scientific fitting.
- SMITH owns SONIC coordinate definitions, special/composite families,
  non-redundant and optional symmetry adaptation, and the SONIC Wilson rows
  obtained by transforming ORACLE's primitive B matrix. It does not regenerate
  primitives or perception data.
- ARCHITECT owns PIC-versus-local-SONIC model selection and construction of the
  nested ZAFF hierarchy. `matrix-zaff` owns its analytic E, E+G and E+G+H
  runtime. ORACLE's old PIC-fit entry point is a compatibility adapter only.
- MORPHEUS owns semi-experimental geometry fitting.
- SENTINEL owns sequential, genetic and Monte Carlo point-selection policy.
- CYPHER owns general structural deduplication and clustering. It is the first
  analysis stage after SENTINEL, MIFUNE or another sampler and is repeated
  after L0, L1 and PL1 refinement. Its RMSD metric is continuous; equivalent
  atoms/fragments are explicit permutations, while hydrogen-bond coordination
  remains a continuous descriptor rather than a hard topology partition.
  Permutation reduction precedes every candidate-count limit and backfills
  discarded label duplicates with later non-equivalent structures. Every
  stage retains its full ordered pool, raw-to-representative mapping, and both
  ordered and symmetry-unique counts. GFN2-xTB does not impose an implicit
  energy cutoff before L0; such a cutoff requires an explicit, independently
  validated opt-in policy.
- KEYMAKER only connects sampler, CYPHER and optimization stages and displays
  their persisted results; it performs no energy evaluation, selection or
  clustering.
- LINK owns electronic-structure minimum/TS optimization, SONIC-to-Cartesian
  realization and E/G/H evaluation, including inner constrained relaxation.
- TRINITY owns harmonic GF/PED, molecular anharmonic-field construction,
  VPT2/VCI and DVR branches. Its field source may be direct QM data or a
  compiled ARCHITECT/ZAFF evaluator.
- VPT2/VCI owns the implemented anharmonic solver module within TRINITY.
- The TRINITY GF/PED module owns implemented harmonic internal-coordinate analysis.
- DVR owns the implemented scan/grid wavefunction module within TRINITY and is the general route for
  low-dimensional PES/profile treatments.
- THERMO owns thermochemical post-processing.
- MATRIX Desktop owns user interaction and orchestration only; the ORACLE
  window owns no chemistry beyond the ORACLE service contract.
