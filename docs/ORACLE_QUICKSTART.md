# ORACLE 0.1.0rc10 quick start

For the complete documentation map, see `docs/ORACLE_DOCUMENTATION_INDEX.md`.

ORACLE is the MATRIX perception layer. It imports molecular structures and
freezes geometry, topology, fragments and pseudo-bonds, rings and aromaticity,
orientation-covariant symmetry, continuous sigma/pi/pi-pi descriptors,
effective atomic numbers, synthons and atom classes, redundant primitive
coordinates (PIC) and their Wilson B matrix.

Every new state uses one scientific descriptor model. Complete QM data select
CM5 charges and Mayer bond orders; geometry-only operation uses the
electronegativity and Pauling estimates of those same observables. Partial
vectors are not mixed, file-format bond labels are not promoted to a competing
model, and the internal connectivity weight is not serialized as a second bond
order.

The same rule applies to structural improvement: CV uses the fixed
radius-aware period-line Gaussian calibration. There is no alternate amplitude
model. Radius tables used by continuous descriptors and by the UFF potential
are invoked through distinct purpose-specific functions, never selected as
competing ORACLE models.

ORACLE deliberately does not build SONIC, optimize geometries, reduce a QM
Hessian or fit a force field. Those capabilities belong respectively to SMITH,
LINK and ARCHITECT/ZAFF. MORPHEUS consumes ORACLE symmetry and TRINITY consumes
the frozen coordinate and derivative contracts.

## Clean installation

Choose all directories on the target machine; no path from the developer's
computer is embedded in the package.

```bash
python3.11 -m venv /path/to/oracle-venv
source /path/to/oracle-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --find-links /path/to/oracle-release/wheels matrix-oracle
cp /path/to/oracle-release/oracle.example.toml /path/to/oracle.toml
export ORACLE_CONFIG=/path/to/oracle.toml
oracle doctor
```

Set `data_dir`, `cache_dir` and `work_dir` in the TOML file or through
`ORACLE_DATA_DIR`, `ORACLE_CACHE_DIR` and `ORACLE_WORK_DIR`.

For integrations, prefer `matrix_oracle.facade`. Optional engines can be
inspected with `matrix_oracle.dependency_status()` and remote QM availability
is represented explicitly with `matrix_oracle.remote_qm_manifest("oracle")`.

## Analyze one structure

```bash
oracle examples /path/to/oracle-examples
oracle analyze /path/to/oracle-examples/benzene.xyz \
  -o benzene.xyzin \
  --report benzene.oracle.json \
  --human-report benzene.oracle.txt \
  --snapshot benzene.topology.json
```

The enriched XYZ contains `#BASIC`, `#SYMMETRY`, `#TOPOLOGY`, `#SYNTHONS`,
`#PRIMITIVES` and `#VALIDATION`. The JSON report is the machine contract; the
text report lists the same essential state in a form suitable for inspection,
including every primitive and all sigma/pi/pi-pi descriptors.

To report an existing frozen state without repeating perception:

```bash
oracle report benzene.xyzin \
  --human-output benzene.oracle.txt \
  --json-output benzene.oracle.json
```

## Parallel perception

Independent structures can be processed using all available processors. The
result order always matches the manifest order and every request must use a
distinct output file.

```json
{
  "schema": "matrix.oracle.batch.v1",
  "requests": [
    {
      "source": "inputs/water.xyz",
      "output": "states/water.xyzin",
      "human_report": "reports/water.oracle.txt"
    },
    {
      "source": "inputs/benzene.xyz",
      "output": "states/benzene.xyzin",
      "report": "reports/benzene.oracle.json"
    }
  ]
}
```

```bash
oracle batch oracle-batch.json --workers 0

Use `ORACLE_MAX_WORKERS` to cap parallelism on memory-constrained hosts.
```

`--workers 0` means `min(number of structures, available logical CPUs)`.

## L1 to PL1 geometry correction

ORACLE implements the accuracy-ladder posterior geometry correction in
primitive space. Core--valence is transversal; BL1 conjugation and the
calibrated PL1 O--H···O(H) term apply to an L1 reference. Interfragment
contacts use the same pseudo-bond representation as intramolecular contacts.

```bash
oracle refine-l1 molecule-l1.xyzin -o molecule-pl1.xyzin
```

The input is preserved. The output is back-transformed, perceived again and
records enabled layers, target count and residual. Detailed equations and
domains are in `docs/science/ORACLE_ACCURACY_LADDER.md`.

LINK may instead add the smooth exponential CV energy, analytic gradient and
Hessian during an optimization. That runtime potential is distinct from the
posterior ORACLE geometry correction.

## Fragment-differential geometry correction

The general low-cost structural path is:

```text
SMILES -> ETKDGv3 -> MMFF94 (UFF fallback) -> target-method optimization
       -> persistent ORACLE state -> LCB25 fragment retrieval
       -> target-method fragment calculations -> all-primitive correction
```

For every supported bond, angle, dihedral and out-of-plane coordinate,
ORACLE transfers
`q(target,low) + [q(fragment,accurate) - q(fragment,low)]`.  The target and
selected fragments must use the same low-level method and conformer identity.
Unsupported environments are reported as fragment-calculation requests.
After simultaneous reconstruction, the aromatic-ring assignments and
finite-group actions frozen before correction are projected again, then the
geometry is reperceived.  Current ORACLE states serialize aromatic decisions
separately in `#AROMATICITY` (`matrix.xyz.aromaticity.v1`) so legacy
`#TOPOLOGY` fingerprints remain stable.

## Downstream hand-off

```bash
# Non-redundant locally symmetry-adapted coordinates
matrix smith build molecule.xyzin

# ZAFF construction when a Cartesian Hessian is present
python -m matrix_architect.cli build molecule.xyzin \
  --output molecule.zaff.json --workers 0
```

ORACLE exposes no force-field compatibility command. ARCHITECT is the sole
constructor and serializer of ZAFF; old ORACLE force-field scripts must be
migrated to `matrix_architect.cli build`.

## Native-engine accuracy ladder

For production optimizations, RDKit is not an optimizer. With `--smiles` it
supplies only a deterministic ETKDG Cartesian embedding; with an XYZ input it
is not imported or called. GFN-FF and GFN2-xTB use the native xTB optimizer.
The electronic-structure stages then have two deliberately different paths,
recorded in
`examples/workflows/oracle_native_accuracy_ladder.json`:

- **GDV/SONIC:** the Gaussian development version (GDV) owns the optimization
  and reads the SMITH/SONIC
  coordinates through `Opt=ReadAllGIC`. Full `CalcFC` is forbidden; use at
  most `CalcHFFC` when an explicit initial-Hessian calculation is justified:
  a completed optimization stores its updated estimated Hessian, which a later
  GDV level can reuse with `ReadFC`. An analytical initial Hessian should be
  requested only after an explicit cost decision. The DPCS3/L1 basis is shipped once in MATRIX and can be embedded
  portably with `matrix smith gaussian-input ... --packaged-basis 3F12-`
  together with a `Gen` route.

  The canonical native-GDV L1 promotion from the final L0 checkpoint is:

  ```text
  #p revDSDPBEP86D3 Gen Pseudo=Read Opt=ReadFC Guess=Read Geom=Checkpoint
  ```

  Here L1 uses `revDSDPBEP86D3` (not `revDSDPBEP86D3BJ`).
  `Pseudo=Read` is required because the packaged 3F12- file is a complete
  Gen/GenECP library, and the blank line between its orbital-basis and ECP
  sections must be preserved.  Do not add `NoSymm`.
- **ORCA/native:** ORCA owns the optimization and uses its own optimization
  coordinates. SONIC is not used to drive that optimization. A later ORCA
  level may read a native ORCA Hessian through `%geom InHess Read` and
  `InHessName`.

LINK is not the optimizer in either path. After every native optimization,
the converged Cartesian geometry is reimported into the persistent ORACLE
state. Atom identity, topology, aromaticity and symmetry are checked, while
continuous descriptors, primitive values, Wilson matrices and SONIC values
are refreshed. Thus persistence belongs to the molecular state; it does not
imply that unrelated programs share an optimizer or coordinate implementation.

BL1/PL1 is not an automatic final step. It is available only when the source
is explicitly a revDSD-PBEP86-D4/3F12- L1/DPCS3 geometry and a calibrated
posterior correction is required:

```bash
oracle refine-l1 \
  revdsd_pbep86_d4_3f12_minus.xyzin \
  -o molecule.PL1.xyzin --json > molecule.PL1.json
```

When invoked under that precondition, the PL1 contract records the preserved aromatic rings, principal moments
(`amu Å^2`) and equilibrium rotational constants `A_e`, `B_e`, and `C_e`
(`MHz`). These constants are calculated from the final PL1 Cartesian geometry
with the default isotopes and are distinct from vibrationally corrected
ground-state constants.

## Desktop

```bash
matrix gui ORACLE molecule.xyzin
# Equivalent standalone entry point after installing matrix-oracle[qt]
oracle-gui molecule.xyzin
```

The ORACLE window imports files or SMILES, displays the hydrogen-complete 2D
structure, launches Avogadro for 3D editing, repeats perception after geometry
changes, exposes bonds/rings/synthons/PIC and writes the complete report. Its
L1-to-PL1 tab contains an explicit ARCHITECT hand-off rather than force-field
controls.

## Reproducibility contract

- Thresholds are serialized with the result.
- Orientation-covariant symmetry does not use arbitrary axes inside a
  degenerate inertia subspace.
- Atom and primitive ordering, topology hashes and B-matrix hashes are
  deterministic.
- A report generated from an existing `xyzin` does not re-perceive or mutate
  the molecular state.
- `oracle_scope_contract()` returns the versioned ownership boundary used by
  the JSON report and publication tests.
