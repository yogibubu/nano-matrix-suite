# MATRIX Enriched XYZ Container

The enriched XYZ file is the canonical communication file between MATRIX
modules.

It starts as a normal XYZ file and is enriched step by step by tools that append
or replace named sections. This is the pipeline spine: each tool can be run
independently, but it consumes the same container and preserves sections owned
by other tools.

## Non-Negotiable Rules

- Use shared MATRIX APIs to read, write and replace sections.
- Preserve unrelated sections exactly when updating a file.
- Do not duplicate parsers in GUI, scripts or individual scientific modules.
- Treat external file formats as adapters. Convert them into enriched XYZ
  sections before downstream consumption.
- Give every section a `SCHEMA` line.
- Keep section names uppercase.

## Minimal Flow

```text
plain XYZ
  -> ORACLE import adapters add #SOURCE and #BASIC
  -> ORACLE perception/matrix-chem adds #SYMMETRY, #TOPOLOGY and #SYNTHONS
  -> matrix-fragments adds #FRAGMENTS, #FRAGMENT_LIBRARY or #ASSEMBLY
  -> matrix-chem adds #VALIDATION
  -> SMITH/matrix-smith adds #GIC and optionally #SYCART
  -> branches:
       matrix-gaussian writes Gaussian inputs or imports QM outputs through matrix-qm
       matrix-orca imports ORCA geometry/Hessian outputs through matrix-qm
       matrix-qm adds #CARTESIAN_HESSIAN, #NORMAL_MODES or #QFF
       TRINITY/matrix-gf adds #GF_PED from #CARTESIAN_HESSIAN plus frozen #GIC
       matrix-rovib adds #ROTATIONAL, #VIBRATIONAL, #DELTABVIB, #CORIOLIS or #QCENT
       matrix-thermo adds #THERMO from BASIC/ROTATIONAL/VIBRATIONAL state
       matrix-morpheus adds #ISOTOPOLOGUES and #MORPHEUS
       matrix-link adds #LINK for external-gradient geometry optimization
       TRINITY/matrix-vpt2-vci adds #VPT2_VCI from normalized anharmonic data
       TRINITY/matrix-dvr adds #DVR
```

Molpro, ORCA and MRCC outputs enter the same flow through `matrix-molpro`,
`matrix-orca` and `matrix-mrcc`: their adapters normalize geometry, charge and
multiplicity into `MolecularGeometry`, then ORACLE import writes the shared
sections.
ORCA additionally writes `#CARTESIAN_HESSIAN` when its output contains a
readable Cartesian Hessian.

The GUI should display and orchestrate this state, not own a parallel data
model.

The same file is also the standalone input contract. A tool may be run directly
from an already prepared `xyzin` file when the sections it needs are present.

## APOC Electronic Population Contract

`#QM_POPULATION` with schema `matrix.qm.population.v1` is owned by APOC
(Atomic and Pairwise Observables from the Charge density). It stores:

- the complete Hirshfeld and CM5 charge vectors;
- the complete Mayer bond-order matrix;
- electron count, molecular charge and source provenance.

APOC reads Gaussian/GDV data directly. For ORCA and other programs it consumes
the exported density or a complete Molden file containing the AO basis and
occupied molecular orbitals. Molden is a migration adapter only. The complete
native electronic state is persisted in TREXIO and contains the AO metric,
basis, orbitals, occupations, density matrices and TD transition densities.
Large matrices remain external to `xyzin`; `#ORBITALS` records their checksummed
TREXIO file. The historical `#GAUSSIAN_TOPOLOGY` section is a read-only
migration input, not a second production contract.

## Gaussian Topology Migration

When ORACLE import reads an older Gaussian `.log` or `.out`, `matrix-gaussian` may
write `#GAUSSIAN_TOPOLOGY` before the topology/synthon pass. Only two Gaussian
quantities are accepted as topology overrides:

- CM5 atomic charges;
- Mayer bond orders.

If APOC CM5 charges are present, `#SYNTHONS` uses them as the atomic charge column
and records `CHARGE_SOURCE QM CM5`. If the complete CM5 vector is absent,
synthons use the ORACLE electronegativity estimate and record
`CHARGE_SOURCE ORACLE electronegativity estimate`.

If a complete Mayer set is present, ORACLE uses it as the unique bond order and
records `BOND_ORDER_SOURCE QM Mayer`. Otherwise the entire structure uses the
fixed-radius Pauling estimate and records `BOND_ORDER_SOURCE ORACLE Pauling
estimate`. The internal connectivity weight is not a second bond order.
Gaussian total bond orders and MOL/SDF/MOL2 bond labels are not fallback
sources. SMITH uses the saved bond orders to
weight endocyclic ring-puckering dihedrals relative to the other bonds in the
same ring.  If the ring bond orders are equivalent within tolerance the RPck
vector is unchanged; if they differ, the more rigid central bonds get smaller
flexibility factors before each RPck vector is normalized.

## Topology Contract

`#TOPOLOGY` is the only molecular graph contract consumed by SMITH, TRINITY,
MORPHEUS, fragments and spectroscopy tools.  It is written by ORACLE perception
(`matrix-chem`) after geometry import and must not be reconstructed privately by
scientific tools.

The canonical section starts with:

```text
#TOPOLOGY
SCHEMA matrix.xyz.topology.v3
INDEXING ATOMS=ONE_BASED
BOND_ORDER_SOURCE ...
[BONDS]
...
[BOND_ORDERS]
...
[BOND_ORDER_COMPONENTS]
COLUMNS ATOM_I ATOM_J BO BO_SIGMA BO_PI BO_PI_PI
...
[RINGS]
...
[AUTOMORPHISMS]
SCHEMA matrix.xyz.topology_automorphisms.v1
...
[AROMATICITY]
...
```

The required graph layer is `[BONDS]`. `[BOND_ORDERS]` and
`[BOND_ORDER_COMPONENTS]` are required whenever
ring-puckering weighting, local-mode selection, GF nonbonded corrections or
torsional/large-amplitude classification depends on bond rigidity. If external
QM bond orders are available, ORACLE uses them as the unique bond order.
Otherwise it writes a fixed-radius Pauling multiplicity alongside the separate
continuous topological edge order. ORACLE alone resolves the multiplicity into
sigma, first-pi and second-pi indices; all consumers use those saved indices.

`[RINGS]` contains canonical one-based atom lists for each elementary ring.
Fused, spiro and bridged systems are not collapsed into a single super-ring:
each elementary ring remains available to SMITH so protected cyclic bends,
ring-puckering source spaces and butterfly coordinates can be generated and
reduced within their own coordinate families.  SMITH may attach ring diagnostics
to `#GIC`, but it does not own or mutate the topology.

`[AUTOMORPHISMS]` contains ORACLE's label-preserving source-to-image maps for
each elementary ring and connected ring system.  SMITH uses these maps for
continuous branch selection in ring paths; it must not infer a full dihedral
group from ring size when heteroatoms, substitution, fusion or spiro/bridged
incidence make only a subgroup chemically admissible.

Weak complexes have two explicit policies.  `SPECIAL_COORDINATES` keeps
fragments separate and lets SMITH build inter-fragment center/orientation
coordinates.  `PSEUDO_BONDS` records selected contacts, for example hydrogen
bonds, as graph edges before ordinary internal-coordinate generation; in that
mode primitive redundancy elimination is allowed, but no artificial ring is
created from the pseudo-contact.

## Gaussian Rovibrational Promotion

Gaussian log/out text is converted once by `matrix-gaussian` before downstream
tools run. `matrix gaussian promote-rovib` promotes harmonic frequencies, IR
intensities, anharmonic chi matrices, rotational constants and vibrational
rotational corrections into shared MATRIX sections:

- `#VIBRATIONAL` stores frequencies, intensities and optional chi values.
- `#ROTATIONAL` stores rotational constants, point group, Watson reduction,
  temperature, dipole components and the DeltaBvib bridge values consumed by
  rovibrational utilities and rotational spectroscopy.
- `#DELTABVIB` stores the normalized DeltaBvib values and, when available, the
  Gaussian alpha rows used to compute them.

TRINITY, Thermo, MORPHEUS and anharmonic workflows consume these sections
rather than reparsing Gaussian output.

`matrix lock rotor-input molecule.xyzin` exports the normalized rotational
state to the browser WMS-Rot input format. `matrix lock rotor-spectrum
molecule.xyzin --out molecule.rotational.csv` calls the native LOCK
Hamiltonian and writes the generated line list. Future
GUI state should record generated line-list/broadened-spectrum artifacts under
`#ROTATIONAL_SPECTRUM`.

## SEFit / MORPHEUS State

`#ISOTOPOLOGUES` stores rotational constants, vibrational and electronic
corrections, diagonal standard uncertainties and the optional symmetric
`COVARIANCE_MHZ2` matrix for each isotopologue. The covariance is expressed in
MHz squared in A/B/C order. MORPHEUS therefore reconstructs correlated
generalized least squares from `xyzin` without needing the original external
observation file.

`matrix semiexp --xyzin molecule.xyzin` updates `#MORPHEUS` by default after a
successful semiexperimental fit. The section uses schema
`oracle.xyz.morpheus.v1` and records the run directory, manifest, report paths,
fitted geometry, parameter/residual/rotational-constant CSV files and summary
diagnostics such as backend, coordinate model, observable, components, RMS,
rank, condition number, iteration count and warning count.

Use `--no-write-section` for standalone benchmark or scratch runs that should
leave the active container unchanged. GUI controllers consume this section
rather than scanning the MORPHEUS output directory.

## LINK Geometry Optimization State

`#LINK` stores the LINK
request/state for SONIC-consuming optimization and PES workflows that are not
fully represented by `#GF_PED`, `#DVR` or `#VPT2_VCI`.  The current use is a
geometry-optimization request that calls an external program at each step to
obtain energy and gradient.
`matrix link prepare molecule.xyzin --run-dir run --engine-command "..."`
writes schema `oracle.xyz.link.v1`, a prepared run manifest and the
persistent request.

The section records:

- external engine command and protocol;
- coordinate model (`gic` or `cartesian`) and active space, with
  `total_symmetric` as the default GIC active-space policy;
- energy/gradient units;
- max-step and trust-region tolerances;
- expected trajectory, final-geometry and energy/gradient log paths.

The LINK runner is autonomous: if `#LINK` is present, it reads
that section and the shared sections it names, then writes outputs back into the
same container. GUI controllers consume `#LINK` through `matrix-link` and
must not duplicate optimizer input parsing.

LINK scan and finite-difference workflows use the same compatibility state but
store point-level data in the run directory instead of embedding every point in
the `xyzin` file.  `matrix link scan-prepare` builds displaced geometries
from the frozen SMITH/SONIC definition, from stored `#NORMAL_MODES`, or from an
explicit Cartesian vector, and writes `link_scan_manifest.json`.  External
single-point calculations return normalized JSON point records with schema
`oracle.link.point_result.v1` containing energy, gradient and optional Hessian
data.  This keeps the scan service available to GF curvature acquisition,
geometry optimization, DVR/PES fitting and later LINK runners without making any
consumer parse electronic-structure logs privately.

## QM Tensor Sections

`matrix-qm` owns the shared tensor sections used after external QM adapters have
finished parsing:

- `#CARTESIAN_HESSIAN` stores atomic numbers, Cartesian coordinates in bohr,
  atomic masses, the packed lower Cartesian Hessian and harmonic frequencies.
- `#NORMAL_MODES` stores normal-mode vectors as a mode by Cartesian-coordinate
  matrix, plus their frequencies.
- `#QFF` stores harmonic and anharmonic frequencies plus indexed cubic and
  quartic normal-coordinate force constants.

`matrix gaussian promote-fchk`, `matrix gaussian promote-log-hessian` and
`matrix orca promote` write these sections from supported external outputs.
TRINITY GF/PED can then run from `matrix gf --xyzin molecule.xyzin` without
reparsing Gaussian FCHK/log or ORCA text. TRINITY VPT2/VCI loaders can read
`#QFF` directly from the same container.

Gaussian FCHK/FCH files are also valid ORACLE import geometry sources:

```bash
matrix link preprocess calc.fchk molecule.xyzin --source-kind fchk
```

In that mode ORACLE import reads only the FCHK geometry, charge and
multiplicity, then computes symmetry, topology and synthons through the common
MATRIX libraries.
The Hessian/QFF/electronic payload remains owned by `matrix gaussian
promote-fchk`, so scientific tools still consume shared sections rather than
private FCHK parsing.

MOL, SDF and MOL2 are accepted as structure-file geometry sources:

```bash
matrix link preprocess molecule.sdf molecule.xyzin --source-kind sdf
matrix link preprocess molecule.mol2 molecule.xyzin --source-kind mol2
```

Their explicit bond blocks are imported as bond-order overrides and then frozen
inside the same `#TOPOLOGY` contract used by XYZ, Gaussian and SMILES inputs.

`matrix-qm` also owns the normalized electronic sections:

- `#ELECTRONIC` stores electronic-state records with canonical columns
  `LABEL`, `ENERGY_HARTREE`, `ENERGY_EV`, `MULTIPLICITY`, `SYMMETRY` and
  `SOURCE`.
- `#TRANSITIONS` stores transition records with canonical columns `FROM`, `TO`,
  `ENERGY_EV`, `WAVELENGTH_NM`, `OSC`, `STRENGTH` and `SOURCE`.
- `#ORBITALS` stores external orbital/density/geometry file records with
  canonical columns `KIND`, `FORMAT`, `ROLE`, `PATH`, `LABEL` and `SOURCE`.
  Supported external file formats include FCHK/FCH, Molden, Cube/Cub and XYZ.

`matrix gaussian promote-fchk` registers the FCHK file in `#ORBITALS` and writes
the ground electronic state when the FCHK contains a total energy. `oracle
gaussian promote-electronic` promotes excited-state energies and oscillator
strengths from Gaussian logs and can register associated Molden/Cube/FCHK files.
GUI and scientific tools consume these sections; they must not parse Gaussian
logs or FCHK files privately.

Molpro and ORCA orbital visualization enters the same `#ORBITALS` layer.
`matrix molpro molden` registers a Molden file already produced by the Molpro
job. `matrix orca molden` runs `orca_2mkl basename -molden` from an ORCA `.gbw`
file and registers the generated Molden file. These commands never write
`#PROPERTIES`; nuclear quadrupole constants and other converted properties
remain owned by the dedicated property adapters below.

`matrix-qm` also owns `#PROPERTIES`, the generic property layer for data that
is not naturally a Hessian, normal-mode block, QFF, electronic transition or
orbital-file record. Each row records `NAME`, `TARGET`, `TARGET_ID`, `ATOM`,
`ISOTOPE`, `VALUE`, `UNIT`, `AXES`, `PROGRAM`, `METHOD`, `LEVEL`, `STATUS`,
`CONVERSION`, `UNCERTAINTY`, `SOURCE` and `COMMENT`. `TARGET` may identify a
molecule, atom, bond, mode, transition or fragment; `ATOM` is one-based and is
kept explicit for nuclear-spin properties. Vector and tensor properties are
stored as comma-separated values with `AXES` documenting the frame/order.

This section is intentionally designed for program-dependent quantities and
unit conversions. For example, a Molpro parser may store a raw electric-field
gradient tensor in atomic units and a converted nuclear quadrupole coupling
constant in MHz as separate records. The converted record must keep the
isotope, source program, method, basis/level and conversion label so downstream
rotational or hyperfine tools can use the value without reparsing Molpro output
or guessing the conversion.

The first implemented property utility is nuclear quadrupole coupling:

- Molpro `expec,fg` output is parsed for `FGXX`, `FGYY`, `FGZZ` and optional
  off-diagonal EFG components. MATRIX stores the raw EFG tensor in atomic units
  and converts it to `NUCLEAR_QUADRUPOLE_COUPLING` in MHz with
  `sign * 234.9647 * Q(barn) * V(a.u.)`. The converted constants use the
  spectroscopic/Pickett convention; Molpro and Gaussian printed EFG tensors
  therefore carry `sign=-1` in the `CONVERSION` metadata.
- Gaussian quadrupole coupling constants are promoted directly because
  Gaussian `output=pickett` reports the constants in MHz. If a legacy Gaussian
  log lacks the Pickett block, MATRIX falls back to the standard EFG tensor and
  records the same Pickett convention in the conversion metadata.
- ORCA quadrupole coupling constants are promoted directly when present; if
  ORCA output contains only an EFG tensor, MATRIX uses the same conversion path
  with the ORCA EFG sign convention recorded explicitly.

The isotope moment used in a conversion is recorded in the `CONVERSION` field.
For Molpro outputs that do not identify the EFG nucleus unambiguously, the
adapter requires an explicit atom index or isotope override.

Use `matrix properties compare reference.xyzin candidate.xyzin --name NAME` for
cross-code and cross-level regressions.  The command compares normalized
`#PROPERTIES` records only, reports max/RMS deltas and exits non-zero if the
requested absolute/relative tolerances are exceeded.  This is the intended
gate for NH3 quadrupole and later electric/magnetic property golden tests.

`matrix gf --xyzin molecule.xyzin` updates `#GF_PED` by default. The section
uses schema `oracle.xyz.gf_ped.v1` and stores the Hessian source, coordinate
source, point group, matrix model, nonbonded correction label, frequencies,
GIC labels/irreps and the PED matrix. If a readable report or CSV directory is
requested, their paths are recorded in the same section. Use
`--no-write-section` only for standalone report/benchmark runs that should not
modify the project container.

`matrix vpt2-vci --xyzin molecule.xyzin` consumes `#QFF` as the canonical
standalone input. `--fchk` and `--qff-file` remain adapter/compatibility entry
points; scientific VPT2/VCI code should not reparse Gaussian output directly.

`matrix vpt2-vci --xyzin molecule.xyzin --run-dir runs/vpt2_vci` writes the
readable report, CSV comparison tables, an `oracle.run.v1` manifest and a
`#VPT2_VCI` section. `matrix vpt2-vci --collect molecule.xyzin` rereads those
outputs, records `OUTPUT_*` pointers and sets the section status to `complete`,
`partial` or `prepared`. GUI controllers consume this normalized state through
`matrix-vpt2-vci`, not by scanning CSV files directly.

## DVR State

`#DVR` stores the normalized DVR workflow request and output pointers:

- source Gaussian scan/path log handled by the adapter workflow;
- run directory, figure directory, prefix, boundary and selected solver;
- rotconst/Cremer-Pople/check-only switches;
- manifest path and expected grid, summary and level-table paths.

The raw Gaussian log remains an external adapter input. `matrix dvr prepare`
normalizes the request, writes an `oracle.run.v1` manifest and, when an `xyzin`
is supplied, updates `#DVR` so the GUI and later workflow steps can discover
the same run state without duplicating parser logic. `matrix dvr run` executes
the same normalized request directly: either from `LOG --outdir` or from an
existing `#DVR` section with `--xyzin`.

After the backend has run, `matrix dvr collect molecule.xyzin` reads the
produced summary/levels/grid/expectation files, detects optional 2D,
anharmonic and Fortran outputs, updates `#DVR` with `OUTPUT_*` pointers and
sets the section status to `complete`, `partial` or `prepared`. The command
`matrix dvr run --xyzin molecule.xyzin` performs this collection immediately
after a successful backend execution. GUI controllers must consume this
normalized state through `matrix-dvr` rather than scanning the run directory
themselves.

## GIC State

`#GIC` stores the frozen coordinate contract, not only a list of Gaussian input
lines. In built files it includes:

- selected primitive coordinates;
- final frozen GICs, including linear-combination coefficients;
- point-group/symmetry-group metadata;
- total-symmetric irrep and active total-symmetric GIC list;
- reduction diagnostics;
- symmetrization diagnostics;
- Gaussian ReadGIC text generated from the frozen state.

Downstream modules should consume the frozen GICs and diagnostics directly and
use `[GAUSSIAN_GIC]` only when writing Gaussian inputs. The shared `xyzin`
stores reusable Gaussian expressions without workflow-specific freeze flags;
the Gaussian input writer adds `Frozen` to non-total-symmetric final GIC labels
when producing a symmetry-preserving optimization input. Optimizers and
least-squares refinements should use `TOTAL_SYMMETRIC_GICS` for
symmetry-preserving active variables and reevaluate the B matrix from the
frozen definition at each geometry step.

## Compatibility

The ORACLE `xyzin` format is the historical source:

- ordinary XYZ block first;
- uppercase appended sections;
- section replacement must preserve all unrelated sections.

MATRIX keeps this behavior and upgrades legacy section schemas from
`oracle.xyzin.*` to `oracle.xyz.*` as modules migrate.
