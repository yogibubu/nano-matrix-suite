# LOCK user guide

LOCK is the MATRIX tool for rotational spectra and for coupling up to four
ESALC large-amplitude coordinates to overall rotation. Energies and rotational
constants use MHz throughout the LOCK artifacts.

## Installation

Install the MATRIX source tree with the repository helper:

```bash
source scripts/matrix_env.sh
matrix-set
matrix-install-runtime-deps
matrix-install-source
```

Installing `matrix-rovib` builds `matrix_rovib._lock_native` automatically with
a C++17 compiler. Check the installed command and compiled kernel with:

```bash
matrix lock --help
python -c "from matrix_rovib import lock_native_available; assert lock_native_available()"
```

## One project from exploration to validation

LOCK keeps exploratory model discovery separate from quantitative refinement,
while preserving state identities, assignments, parameter paths and input
provenance. Create the project from a JSON molecular identity:

```bash
matrix lock project create --name malonaldehyde \
  --identity molecular-identity.json --out lock_project.json
```

Record the exploratory result with its artifacts, objective evidence gates and
registries, then request promotion:

```bash
matrix lock project record lock_project.json --stage explore \
  --artifacts explore-artifacts.json --evidence explore-evidence.json \
  --state-registry states.json --parameter-registry parameters.json
matrix lock project status lock_project.json
matrix lock project promote lock_project.json --to refine
```

Exploration must establish the coordinate model, symmetry, stable state
registry, qualified surface and parameter mapping. Refinement must converge at
full parameter rank, pass basis convergence and physical guards, and define a
held-out set before promotion to validation. Existing registry entries cannot
change between stages; parameter and assignment registries may only be
extended. The **Scientific workflow** tab in LOCK Studio reads the same project
and displays the gates, QM-to-fit shifts and information source of every
parameter.

For multidimensional contractions, `contract_nmode_vscf_to_adaptive_surface`
selects the smallest cross-validated polynomial that reaches the requested
error. If no polynomial is adequate, it retains the complete tensor grid and
projects its interpolated values directly into the oscillator basis. The
resource planner similarly selects dense or matrix-free diagonalization for
each block and binds reusable subspaces to the exact calculation contract.

## WMS-Rot, LOCK, and other spectroscopy programs

WMS-Rot and LOCK have separate delivery roles:

- **WMS-Rot is the reduced web edition.** It runs in the browser for immediate
  rigid and semi-rigid rotational spectra and lightweight fitting.
- **LOCK is the complete installed edition.** It adds DVR large-amplitude
  motion, coordinate-dependent tensors, rovibronic coupling, multiple spins,
  hyperfine structure, external fields, molecular symmetry, global refinement,
  versioned artifacts and compiled matrix-free kernels.

The distinction is about scope and deployment. WMS-Rot remains a supported
first-party web tool and a regression reference for the overlapping LOCK
rotational limit.

| Program | Main strength | LOCK comparison |
| --- | --- | --- |
| SPFIT/SPCAT | Mature encoded effective Hamiltonians, fits and catalogs | Import/export plus native coupled-`F` reproduction of the 970-component CH3O data set |
| XIAM | IAM fits for up to three threefold internal rotors | Compare methyl-rotor torsion-rotation limits |
| ERHAM | Effective rotational Hamiltonian for one or two periodic LAMs | Compare effective splittings and fitted constants |
| BELGI/RAM36 | High-order rho-axis torsion-rotation fits | Compare matching one-rotor operator sets |
| PGOPHER | Broad effective spectral simulation, fitting, spin and fields | Compare effective levels, strengths and field limits |
| TROVE | Full variational nuclear motion for general polyatomics | Compare reduced isolated-state rovibrational limits; TROVE covers broader full-dimensional motion |
| WMS-Rot | No-install browser rotation workflow | Reduced web edition of the MATRIX rotational workflow |

### Three crossed examples

The repository contains three executable comparisons with different scopes:

```bash
python examples/lock/cross_rigid/run.py \
  --out docs/reports/lock_cross_rigid_20261015.json
python examples/lock/cross_internal_rotor/run.py \
  --out docs/reports/lock_cross_internal_rotor_20261015.json --workers 4
python examples/lock/qm_seeded_refinement/run.py \
  --out docs/reports/lock_qm_seeded_refinement_20261015.json --workers 4
```

The first checks the common rigid limit of LOCK, WMS-Rot, and an actual SPFIT
run. The second compiles and executes XIAM and ERHAM reference inputs and checks
a two-rotor LOCK DVR model, including serial/parallel parity. The third starts
from B3LYP constants, a torsional surface, and kinetic/rotation tensors for
2-methylfuran, then refines them against 39 measured transitions and predicts
14 held-out transitions. Each README states where Hamiltonians differ, so a
shared limit is not presented as full program equivalence.

LOCK adds value beyond the common limits through arbitrary one- to four-LAM DVR,
coordinate-dependent tensors, spin and hyperfine contraction, common fitting
and intensity artifacts, compiled kernels, and deterministic parallel blocks.
Its numerical diagnostics expose rank, bounds, Hermiticity, state parents, and
serial/parallel parity instead of accepting a small training residual alone.

The scientific sources used for this scope map are Pickett's
[SPFIT/SPCAT documentation](https://cdms.astro.uni-koeln.de/classic/predictions/pickett/spinv.html),
Groner's [internal-rotor review](https://doi.org/10.1016/j.jms.2012.06.006),
the [PGOPHER program paper](https://doi.org/10.1016/j.jqsrt.2016.04.010),
and the [TROVE method paper](https://doi.org/10.1016/j.jms.2007.07.009).

### Coupled multi-LAM model

`ram_multi_top_surface` builds a product DVR for one to four periodic motions.
It accepts a full constant kinetic matrix, arbitrary product Fourier terms in
the potential and rotational metric, one rho vector per coordinate, and a
separate molecular symmetry order for every periodic axis. LOCK forms the
direct product of those symmetry sectors and retains complete degenerate
manifolds at the contraction boundary.

The executable example combines two threefold rotors, torsion–torsion and
torsion–rotation coupling, electron spin rotation, zero-field splitting, one
quadrupolar nucleus, a second magnetic nucleus, electron–nuclear and
nuclear–nuclear terms, and hyperfine-resolved intensities:

```bash
python examples/lock/multi_lam_spin/run.py \
  --out docs/reports/lock_multi_lam_spin_20261015.json
```

In KEYMAKER open **Rotational spectroscopy**, select **LAM and internal
rotors**, choose the TRINITY/LOCK NPZ surface, and set only the maximum `J`,
the number of contracted LAM states, retained levels, and workers. The panel
creates the level artifact and optional transition table.

### Finite-group rovibrational symmetry in the DVR solver

For an ESALC scan, TRINITY can derive the symmetry action without user-entered
group or coordinate labels. Pass the ORACLE-enriched input to
`build_lock_surface_from_esalc_scan` and omit `coordinates` and `periodic`:

```python
surface = build_lock_surface_from_esalc_scan(
    "esalc_surface.csv",
    "esalc_geometries.xyz",
    oracle_geometry_xyz="oracle_input.xyzin",
)
```

TRINITY uses SMITH's frozen GICs (building them from the ORACLE artifact when
needed) to evaluate the torsions on the sampled geometries. The input must
contain the certified ORACLE topology, coordinate atlas and primitive contract
required by SMITH, plus the PI contract described below. TRINITY sorts the scan
into the coordinate grid and derives the grid permutations and compensating
body rotations in the exact Cartesian embedding used for the kinetic metric.
The automatic route keeps the scan's Cartesian embedding instead of applying
independent Kabsch rotations before differentiating it. Supply a continuous,
consistently oriented scan with a complete uniform grid closed under the group.

The surface stores the full action as `metadata.oracle_pi_grid_action`.
`solve_lam_rotation` and `matrix lock` consume this embedded action automatically;
the original ORACLE input and scan files are not needed to solve a saved
surface. Old ORACLE surfaces that only store paths must be rebuilt. The
coupled action is represented by `PIGridLAMRotationSymmetry` and checks both
contraction closure and Hamiltonian invariance.

#### ORACLE permutation–inversion extension for internal rotors

The normal ORACLE import and accepted-geometry rebuild now write
`#PERMUTATION_INVERSION`, schema `matrix.oracle.permutation_inversion.v1`.
No molecular-group name, torsional coordinates, or rotor list is required.
ORACLE reuses its labelled bond graph and examines both sides of each acyclic
single bond. An admitted generator must rotate an entire top by exactly
`2*pi/n`, induce a unique bijection of its nuclei, and preserve the complete
labelled topology. Atom positions are not adjusted to manufacture symmetry.
The default maximum Cartesian residual is `1e-5` Å.
ORACLE's JSON and human-readable reports also expose the PI group order and
the number of certified directed rotor generators.

The contract stores:

- atom and nuclear-isotope labels (standard ORACLE isotopes by default);
- the point-group and internal-rotor generators and their provenance;
- zero-based atom permutations, an inversion bit, and a fixed composition law;
- each rotor's directed axis, top atoms, cyclic order, and geometric residual;
- the generated closure and generator words, plus diagnostics for uncertified tops;
- fingerprints that reject stale geometry, topology, or point-group sections.

Products apply the right operation first. For coordinates stored as rows,
`(p, s) X = (-1)**s X[argsort(p)]`; inversion bits combine by XOR. Closure is
computed from these permutations, with no assumed direct product and no
molecule-specific group table. The simultaneous presence of top exchange and
internal cycles therefore retains their actual conjugation relations.

```python
from matrix_oracle import read_permutation_inversion_symmetry

pi = read_permutation_inversion_symmetry("oracle_input.xyzin")
print(pi.order, pi.generator_sources)
for rotor in pi.rotors:
    print(rotor.axis, rotor.top_atoms, rotor.order)
transformed_geometry = pi.generators[0].apply(coordinates_angstrom) if pi.generators else coordinates_angstrom
```

All MATRIX tools can import the same API from `matrix_chem`, without depending
on LOCK or the ORACLE application. `pi.to_dict()` and
`OraclePermutationInversion.from_dict(payload)` transport the versioned contract.
`pi.nuclear_masses_amu()` resolves canonical `element:mass-number` labels.
`derive_permutation_inversion_grid_action(pi, geometries, masses)` supplies
grid target indices and proper compensating rotations for every operation;
its result also supports `to_dict()` and `from_dict()`. The schemas are
`docs/schemas/matrix.oracle.permutation_inversion.v1.json` and
`docs/schemas/matrix.oracle.pi_geometry_grid.v1.json`. Consumers must preserve
the flattened grid order and embedding associated with these arrays.

For an explicitly substituted isotopologue, rebuild through
`build_permutation_inversion_symmetry(..., nuclear_labels=...)`, supplying
one nuclear label per atom and ORACLE's frozen bonds/edge labels. Only
operations preserving both element and nuclear label survive. This does not
select one entry implicitly from a catalogue of alternative isotopologues.

The explicit closure budget defaults to 4096 operations. Above it, ORACLE
retains the exact generators, leaves `operations` and `words` empty, and sets
`order` to `None` (`ORDER UNEXPANDED` in the artifact). A consumer can call
`expand(max_operations=...)`; it either returns the complete closure or raises
`PIExpansionLimit`. A partial group is never passed off as a complete group.
The equilibrium rigid-cycle search uses local spatial searches. The optional
scan extension uses explicitly bounded, anchored graph-automorphism searches.

The equilibrium contract describes a **kinematic subgroup for rigid cyclic bridge rotors**. A distorted
top without a certified rigid cycle is recorded in `rotor_diagnostics`;
`NO_CERTIFIED_RIGID_CYCLE` does not mean that the torsion has period one.
Ring pseudorotation, inversion tunnelling through a new pathway, and the
energetic feasibility of a motion are not inferred from one geometry. A scan
and the rovibrational Hamiltonian must establish the applicable dynamical
symmetry. In particular, pure internal permutations are not assigned a
fictitious identity body rotation: the compensating rotation depends on the
chosen embedding. The distinction between a molecular PI group and its
coordinate/rotational representation follows the treatment of
[ethane G36 and G36(EM)](https://doi.org/10.3390/sym11070862).

For each operation, the solver contracts the combined grid permutation and
point-dependent rotational matrix with its computed LAM eigenvectors. It
verifies the group multiplication law, checks Hamiltonian invariance, and
diagonalizes the isotypic blocks. Rotational matrices use cached elementary-axis
eigensystems and bounded grid batches. Characters are derived from the finite
class algebra, without a molecule-specific character table; this LOCK route
currently accepts expanded groups of at most 256 operations. Labels `A`, `PI1`,
etc. identify these computed irreps, not conventional spectroscopic labels.
Levels export `rovibrational_irrep`; line tables export `rovib_irrep_l` and
`rovib_irrep_u` separately from the legacy torsional labels.

The retained LAM x rotation space must be closed under every group operation.
If the contraction truncates a transformed partner state, increase
`lam_state_count` or use a symmetry-adapted contraction. The code does not
average or adjust a noninvariant Hamiltonian to force agreement. A finite
spectral derivative applied independently to rotated Cartesian samples can
lose covariance. The transport API below changes frame after discretization
and preserves the chosen finite approximation exactly.
Explicit factorized actions remain available through `LAMRotationSymmetry`
for models where that factorization is valid.

### Deformable tops certified on a scan

`extend_permutation_inversion_from_scan` is shared by ORACLE and all consumers.
The automatic SMITH scan import invokes it after sorting the full grid. The
frozen contract carries canonical labelled bonds; no graph is reperceived.
Candidate permutations fix the frame and bond axis, preserve isotope and edge
labels, and move all off-axis top nuclei. Admission requires a unique geometric
match at every grid point and a constant cyclic translation along one scan
coordinate. The default geometric tolerance remains `2e-4` Å, as in the shared
grid-action API. The code does not idealize a distorted geometry.

```python
from matrix_oracle import extend_permutation_inversion_from_scan

extended = extend_permutation_inversion_from_scan(
    pi, frames_flat, masses, grid_shape=grid_shape,
)
```

Scan-certified rotors carry `certification="scan_translation"` and a SHA-256
of the sampled geometries and grid shape. Their portable contract has scope
`KINEMATIC_SCAN_CERTIFIED_BRIDGE_ROTORS`. A limit of 256 candidate permutations
per top bounds graph searches; exhausting it raises `PIExpansionLimit` rather
than returning an incomplete result. These checks establish sampled kinematic
symmetry; they do not establish barrier accessibility or a QM method. The
solver checks potential invariance before contraction, then Hamiltonian
invariance. Old PI contracts without `labelled_bonds` must be rebuilt before
using this extension.

### Coordinate-dependent body frames

```python
from matrix_rovib import (
    transport_lam_rotation_surface, solve_lam_rotation,
    lam_rotation_grid_wavefunctions,
)

moved = transport_lam_rotation_surface(surface, rotations)
result = solve_lam_rotation(moved, j_values=(0, 1, 2), lam_state_count=25)
psi = lam_rotation_grid_wavefunctions(moved, result, 1)
# psi.shape == (number_of_grid_points, 3, number_of_retained_states)
```

`rotations[q]` is a proper row-coordinate rotation: `X_new = X_old @ S`.
The NPZ metadata stores `matrix.lock.body_frame_transport.v1`. All surface
coefficient arrays, including dipoles, and the result's contracted coefficients
remain in the reference embedding. Output amplitudes use the transported
basis `B_new = W(S) B`; the Hamiltonian transforms as `H_new = W H W†`.
The contracted matrix is consequently unchanged, even if the transported basis
is not separable into a scalar LAM basis and a rotational factor. This avoids
both redifferentiating rotated samples and projecting them back onto an
incompatible truncated scalar basis. Transition intensities continue to use
consistent reference-frame dipoles and coefficients.

`lam_rotation_surface_from_cartesian_grid(..., align=True)` now constructs its
metric in the centered input embedding and records the Kabsch rotation as this
exact transport. Repeated transports compose. Independently sampled trajectories
in different coordinate-dependent embeddings still require their relative
rotation field to identify the same discretization.

### Reproduce the two-top and QM-predicate qualifications

```bash
python tools/validation/validate_lock_pi_transport.py --out pi-qualification.json
python examples/lock/qm_seeded_refinement/run_predicates.py --out qm-fit.json
# Continue an interrupted or evaluation-limited run from its last parameters:
python examples/lock/qm_seeded_refinement/run_predicates.py --resume qm-fit.json --out qm-fit.json
```

The two-top test uses a synthetic bent frame, cross kinetic coefficient,
rotation–torsion coupling, and top exchange; an independent grid-flux
Hamiltonian supplies its spectral reference. It includes grid, contraction,
orientation, frame-transport, and serial/parallel checks. Timings distinguish
the metric kernel, contraction kernel, and complete J-block workload.

The predicate example refines seven core parameters on 34 published
2-methylfuran lines and holds out 19. The recorded fit reduces training RMS
from 291.901 to 6.789 MHz and validation RMS from 259.882 to 5.529 MHz.
`F_scale` and `V6_scale` contact their bounds. The result does not reproduce the
0.1 MHz measurement uncertainty; numeric convergence is reported separately
from model adequacy. The source hashes, seven predicate residuals, bounds,
resumption history, and full requested model are retained in the report.

The primary DMTP Tables S1–S3 are transcribed in
`tests/fixtures/lock/dmtp_qm_tables_s1_s3.json`, preserving printed signs and
missing coefficients. They supply an equilibrium geometry and 1D/2D potential
expansions. They do not supply the full Cartesian scan needed by ORACLE's
scan certification. Printed mixed sine/cosine conventions are retained without
an inferred correction; this fixture is not a claimed DMTP native fit.

### Contract transverse modes with VSCF

For a nonperiodic tunneling coordinate, LOCK can retain selected transverse
modes explicitly and contract the remaining sampled modes by vibrational
self-consistent field (VSCF). The potential is represented as one-mode cuts
plus pure pair increments. Every pair increment is formed after subtracting
both one-mode cuts, so it vanishes on either coordinate axis and is not counted
twice.

Two public MATRIX-GF entry points cover the supported representations:

```python
from matrix_gf import (
    contract_nmode_vscf_to_active_surface,
    solve_diagonal_pair_vscf,
)
```

`contract_nmode_vscf_to_active_surface` uses polynomial oscillator operators
and returns a path-dependent zero-point correction, the effective potential in
the active LOCK coordinates, modal vectors, projection errors, and iteration
counts. `solve_diagonal_pair_vscf` works directly with arbitrary one-mode DVR
Hamiltonians and pair potentials diagonal on their product grids. It returns
the converged modal basis and residual pair potentials for an optional VCI
correction beyond VSCF.

The workflow rejects incomplete symmetry sampling, rank-deficient effective
surfaces, failed SCF convergence, nonpositive modal variances, and an effective
surface whose projection error exceeds the requested tolerance. Mode labels
are transported outward from the saddle by maximum overlap; ORACLE generates
the symmetry-related branch. Use the same lower-level electronic surface for
the path, Hessians, and transverse increments. A higher-level one-dimensional
barrier may be added as

```text
V(s,q) = V_HL(s,0) + V_LL(s,q) - V_LL(s,0).
```

Converge the path grid, modal basis, active grid, polynomial degree, and
successive n-mode increments before using the result as a QM predicate. The
predicate width must include the observed hierarchy change; it must not be
chosen from the experimental residual.

## Fit an assigned spectrum

The normal LOCK input is a CSV table. Quantum numbers are written as the
physical values used by spectroscopists: write `0.5` for `J=1/2`; doubled
integer quantum numbers are not used in this interface. A closed-shell example
is:

```csv
label,frequency_MHz,uncertainty_MHz,lower_J,lower_Ka,lower_Kc,upper_J,upper_Ka,upper_Kc
1_01-0_00,10000.125,0.020,0,0,0,1,0,1
1_10-1_01,18750.411,0.030,1,0,1,1,1,0
2_02-1_01,20110.832,0.020,1,0,1,2,0,2
```

Fit it with one short command:

```bash
matrix lock fit molecule.xyzin assigned-lines.csv \
  --vary A B C DJ \
  --out lock-fit.json \
  --fitted-xyzin molecule-fitted.xyzin \
  --catalog lock-fit-catalog.csv \
  --plot lock-fit-residuals.svg
```

For open-shell and hyperfine spectra add `lower_N`, `lower_J`, `lower_F` and
the corresponding upper columns. The spin model can be embedded in the xyzin
file or supplied with `--model spin-hyperfine.json`. Familiar short parameter
names are accepted:

| Input name | Quantity |
| --- | --- |
| `A B C` | rotational constants |
| `DJ DJK DK D1 D2` | quartic Watson constants |
| `HJ HJK HKJ HK H1 H2 H3` | sextic Watson constants |
| `EPS` | isotropic electron spin-rotation constant |
| `aF:H` | Fermi contact for the nucleus labelled `H` |
| `chi_aa:14N` | `aa` quadrupole component for `14N` |
| `T_aa:H` | `aa` electron-nuclear dipolar component for `H` |

Rows can contain a `dataset` column and an `include` column. `include=0`
leaves a row out without deleting it. `--loss soft_l1` enables a robust fit;
LOCK always records standardized residuals and flags points beyond the chosen
`--outlier-threshold`. JSON term values and unresolved blends are available in
the advanced contract.

SPFIT `.lin` files can be imported directly with `--format spfit`. This is a
compatibility route; new LOCK projects should use the smaller table above.

### Fit through KEYMAKER

Open **Rotational spectroscopy** in KEYMAKER and use the **LOCK
assigned-spectrum fit** panel. Choose the line table, optionally choose the
spin model, and type the constants to vary as `A, B, C, DJ`. KEYMAKER creates
the command, fit report, fitted xyzin, observed/calculated table, and residual
plot. The advanced JSON request is not required.

## Rigid-rotor spectrum

Generate a line list from the `#ROTATIONAL` section of an `xyzin` file:

```bash
matrix lock rotor-spectrum molecule.xyzin \
  --out lock-rotor-lines.csv \
  --plot lock-rotor-spectrum.png \
  --j-max 30 \
  --reduction S
```

Export the supported text representation of the same rotor input:

```bash
matrix lock rotor-input molecule.xyzin \
  --out lock-rotor-input.txt \
  --j-max 30
```

## Electron spin, hyperfine structure and resolved intensities

Create a `spin-hyperfine.json` model. Angular momenta are doubled integers, so
`two_S = 1` means `S = 1/2` and `two_I = 2` means `I = 1`. Quadrupole tensor
components are ordered `aa, bb, cc, ab, ac, bc` in MHz:

```json
{
  "schema": "matrix.lock.spin_hyperfine.v1",
  "tensor_frame": "body-fixed a,b,c",
  "coupling_tree": "N+S=J; sequential-nuclear-spins=I; J+I=F",
  "electron": {
    "two_S": 2,
    "isotropic_spin_rotation_MHz": 80.0,
    "anisotropic_spin_rotation_tensor_MHz": [12.0, -5.0, -7.0, 0.2, 0.1, -0.1],
    "zero_field_splitting_tensor_MHz": [-10.0, -10.0, 20.0, 0.0, 0.0, 0.0]
  },
  "nuclei": [
    {
      "label": "14N-1",
      "two_I": 2,
      "quadrupole_tensor_MHz": [2.0, -1.0, -1.0, 0.2, 0.1, -0.1],
      "fermi_contact_MHz": 25.0,
      "isotropic_nuclear_spin_rotation_MHz": 0.02,
      "electron_nuclear_dipolar_tensor_MHz": [-1.0, -1.0, 2.0, 0.1, 0.0, 0.0]
    },
    {
      "label": "14N-2",
      "two_I": 2,
      "quadrupole_tensor_MHz": [1.5, -0.5, -1.0, 0.1, 0.0, 0.05]
    },
    {
      "label": "D-1",
      "two_I": 2,
      "quadrupole_tensor_MHz": [0.3, -0.1, -0.2, 0.0, 0.02, 0.01]
    }
  ],
  "nuclear_spin_spin": [
    {
      "left": "14N-1",
      "right": "14N-2",
      "isotropic_MHz": 0.01,
      "dipolar_tensor_MHz": [-0.1, -0.1, 0.2, 0.0, 0.01, 0.0]
    }
  ]
}
```

Solve the field-free fine and hyperfine levels with:

```bash
matrix lock spin-hyperfine molecule.xyzin spin-hyperfine.json \
  --out lock-spin-levels.json \
  --n-max 10 \
  --levels-per-f 128 \
  --dipole-debye 1.0 0.0 0.0 \
  --temperature-k 5.0 \
  --assembly-backend auto \
  --diagonalizer-backend auto
```

The same model can be stored in the `xyzin` `#SPIN_HYPERFINE` section through
the library function `write_spin_hyperfine_section`. In that case omit the JSON
argument:

```bash
matrix lock spin-hyperfine molecule.xyzin \
  --out lock-spin-levels.json --n-max 10
```

LOCK couples `N+S=J`, couples all nuclear spins sequentially to `I`, and then
couples `J+I=F`. The number of nuclei is determined by the array rather than by
numbered input fields. Symmetric Cartesian tensors use the order
`aa,bb,cc,ab,ac,bc`; LOCK removes their trace before the rank-2 contraction.
The result JSON contains mixed-state line strengths and thermal intensities
when `--dipole-debye` is present. The compiled kernel assembles the `F` blocks;
the Python backend is available for numerical parity checks.

For a DVR/LAM calculation, store coordinate-dependent spin tensors in the v3
surface artifact and add `--lam-surface`:

```bash
matrix lock spin-hyperfine molecule.xyzin spin-hyperfine.json \
  --lam-surface lock_lam_rotation_surface.npz \
  --lam-states 24 --lam-levels-per-n 120 \
  --n-max 8 --levels-per-f 160 \
  --temperature-k 5.0 \
  --out lock-lam-spin-levels.json
```

If the surface has no `dipole_au`, supply a constant body-fixed dipole with
`--dipole-au MU_A MU_B MU_C`. Tensor-surface keys are:

- `electron.anisotropic_spin_rotation_tensor_MHz`;
- `electron.isotropic_spin_rotation_MHz`;
- `electron.zero_field_splitting_tensor_MHz`;
- `nucleus:LABEL.quadrupole_tensor_MHz`;
- `nucleus:LABEL.fermi_contact_MHz`;
- `nucleus:LABEL.isotropic_nuclear_spin_rotation_MHz`;
- `nucleus:LABEL.electron_nuclear_dipolar_tensor_MHz`;
- `pair:LEFT|RIGHT.isotropic_MHz`;
- `pair:LEFT|RIGHT.dipolar_tensor_MHz`.

Scalar values have shape `grid_shape`; rank-2 tensors have shape
`grid_shape + (6,)`. LOCK first contracts every component with the retained
DVR functions and then transforms it with the coupled LAM--rotation
eigenvectors. Constant model parameters are used when a named surface is
absent.

## ESALC scan followed by LOCK

Acquire a periodic torsional scan and continue directly through the coupled
calculation:

```bash
matrix lock tunneling esalc-scan \
  --oracle-xyzin molecule.xyzin \
  --esalc-coordinate torsion \
  --outdir lock-torsion \
  --boundary periodic \
  --torsional-symmetry-order 3 \
  --nuclear-spin-weights 2 1 1 \
  --solve-lock \
  --lock-j-max 10 \
  --lock-lam-states 24 \
  --lock-levels-per-j 128 \
  --lock-dipole 1.0 0.0 0.0 \
  --lock-temperature-k 4.0
```

Use `--boundary nonperiodic` for inversion or puckering. Repeat
`--esalc-coordinate` once for a coupled two-coordinate DVR:

```bash
matrix lock tunneling esalc-scan \
  --oracle-xyzin molecule.xyzin \
  --esalc-coordinate inversion \
  --esalc-coordinate puckering \
  --outdir lock-two-lam \
  --boundary nonperiodic \
  --solve-lock
```

The direct workflow writes the acquired surface in the scan directory and a
complete LOCK run under `OUTDIR/lock`.

## Solve an existing surface

Run the complete workflow from a previously generated surface:

```bash
matrix lock workflow lock_lam_rotation_surface.npz \
  --outdir lock-run \
  --j-min 0 \
  --j-max 12 \
  --lam-states 32 \
  --levels-per-j 160 \
  --rotational-xyzin molecule.xyzin \
  --dipole 1.0 0.0 0.0 \
  --temperature-k 5.0
```

`--rotational-xyzin` adds equilibrium Watson quartic and sextic constants.
Coordinate-dependent Watson and dipole surfaces stored in the NPZ artifact are
contracted automatically.

For explicit output paths use the lower-level solver:

```bash
matrix lock lam-rotation lock_lam_rotation_surface.npz \
  --out lock-levels.json \
  --lines lock-lines.csv \
  --j-max 12 \
  --lam-states 32 \
  --levels-per-j 160 \
  --assembly-backend auto \
  --diagonalizer-backend auto
```

The automatic backend selects compiled block assembly, partial dense
diagonalization or matrix-free ARPACK according to the measured crossover
policy. Use explicit backend flags for reproducibility studies and parity
checks.

For two to four LAM coordinates, add `--cut-product-count N` to
`lam-rotation` or `workflow`. LOCK solves one-dimensional cuts through the
grid minimum using the frozen-coordinate inertia and orders products by
their summed excitation energy separately in each translation sector.
The cutoff retains tied products. LOCK applies the full coupled kinetic
and potential operators in this subspace and reports its actual size in
the level artifact. Increase `N` to check both individual frequencies and
symmetry splittings, which can converge at different rates.

`--reuse-conjugate-sectors` uses time reversal for rotational blocks if the
retained LAM subspaces and contracted operators satisfy it. LOCK transforms
the eigenvectors into the partner sector and solves both sectors explicitly
when the check fails. This optimization applies to the regular translation
blocks. Custom rovibrational symmetry and explicit J,K contraction use their
own existing block solvers.

### Complete rho-axis refinement

The 2-methylfuran example runs the 21-parameter, 17,894-line fit through
`J=70`. Its default Jacobian includes analytic response of the contracted
torsional basis, and the optimizer records bounds, trust radius, robust loss,
rank, singular values, covariance, and every accepted step:

```bash
python examples/lock/belgi_2mf_global/refine_k.py \
  --out lock-ram-k-fit.json.gz \
  --jacobian analytic --loss soft_l1 --workers 4 \
  --checkpoint lock-ram-k.checkpoint.json
```

Resume the same fit with `--resume --checkpoint lock-ram-k.checkpoint.json`.
The checkpoint verifies the parameter order and starting artifact before it
restores scaled coordinates. Use `validate_lock_ram_k.py` without `--full` for
the low-J CI gate and with `--full` to replay all frozen transitions.

For a large global fit, `--jacobian-refresh-interval N` reuses one exact
Jacobian for up to `N` accepted steps. The default interval of one preserves
the conservative full-refresh policy. Reused Jacobians are updated by the fit
policy and every proposed step is still accepted or rejected from a complete
Hamiltonian evaluation.

For high-J avoided crossings, LOCK optimizes complete pairs of adjacent
asymmetric-top ladders and can exchange both ladder tails at one common
crossover.  The assignment audit is independent of molecule-specific line
numbers.  On the complete 2-methylfuran set it reduces the LOCK--BELGI RMS from
3.455 to 2.495 kHz. An unregularized continuation with a refreshed analytic
Jacobian followed by two reused-Jacobian steps reaches 0.468 kHz at rank 21/21.
The corresponding observed-line RMS is 108.824 kHz versus 108.823 kHz for the
published BELGI frequencies. This is equivalence at the resolution of Table
S3, whose observed frequencies and residuals are both printed to 1 kHz.

Reproduce or continue the accepted state with:

```bash
python examples/lock/belgi_2mf_global/refine_k.py \
  --start-report docs/reports/lock_belgi_2mf_operator_parity_20261016.json.gz \
  --target belgi --jacobian analytic --jacobian-refresh-interval 3 \
  --step-prior-sigma 1e12 --parity-rms-target-khz 0.5 \
  --resume \
  --checkpoint docs/reports/lock_belgi_2mf_unregularized_convergence_20261016.checkpoint.json \
  --out lock-belgi-equivalence.json.gz
```

Resolve the remaining difference by quantum-number regime without changing
the fitted spectrum:

```bash
python tools/validation/audit_lock_belgi_differential.py \
  --fit-report docs/reports/lock_belgi_2mf_operator_parity_20261016.json.gz \
  --lines examples/lock/belgi_2mf_global/lines.csv.gz \
  --out lock-belgi-differential.json --check
```

The report separates $J$, torsional-state, and symmetry subsets and evaluates
the seven Watson sextic response limits on a held-out fifth of the lines. The
response coefficients are diagnostic and are never substituted for physical
LOCK constants. `RAMOneTopParameters` accepts `HJ`, `HJK`, `HKJ`, `HK`, `h1`,
`h2`, and `h3`; a fit may request only the derivative columns it varies.

The exact follow-up uses LOCK Hellmann--Feynman line derivatives rather than
symmetric-top proxies:

```bash
python tools/validation/tomograph_lock_belgi_operators.py \
  --fit-report docs/reports/lock_belgi_2mf_operator_parity_20261016.json.gz \
  --lines examples/lock/belgi_2mf_global/lines.csv.gz \
  --verify-nonlinear --out lock-belgi-operator-tomography.json --check
```

The six additional sextic columns have rank six and condition number 10.62.
Their nonlinear held-out RMS is 1.420 kHz and the complete nonlinear RMS is
1.401 kHz when applied to the earlier, incompletely converged 21-parameter
state. The subsequent unregularized continuation reaches 0.468 kHz without
these added operators. The tomography therefore diagnoses residual structure;
it is not evidence that the published 21-operator BELGI model is incomplete.

### General RAM36 operator registry

Higher-order rho-axis terms can be supplied without adding a dedicated code
path for each molecule. `RAM36OperatorTerm` uses the published
`k,n,p,q,r,s,t` indexing convention and constructs the Hermitian half-sum

`J^(2k) Ja^n Jb^p Jc^q p_alpha^r cos(3s alpha)`

or the corresponding sine term. LOCK rejects negative indices, simultaneous
cosine and sine harmonics, non-finite coefficients, and terms with odd total
momentum order. The solver accepts these entries through
`higher_order_terms`:

```python
from matrix_rovib import RAM36OperatorTerm, solve_ram_one_top_k_contracted

terms = (
    RAM36OperatorTerm(0.125, k=1, label="J2"),
    RAM36OperatorTerm(-2.1e-5, n=1, r=3, label="p3Ja"),
)
result = solve_ram_one_top_k_contracted(
    parameters,
    j_values=range(0, 71),
    higher_order_terms=terms,
)
```

`RAM36OperatorParameter` groups several monomials under one fitted coefficient,
which is required for difference operators and products such as
`(Pb^2-Pc^2)(1-cos(3 alpha))`.  Its analytic derivative is exposed as
`ram36:<name>`.  `RAM36_CS_AB` checks the parity of `Ja`, `Jb`, `Jc`,
`p_alpha`, cosine and sine factors before a parameter enters the model.

The general fitter `fit_ram36_nonlinear` accepts any RAM36 predictor and its
analytic Jacobian. It collapses blends, uses pivoted QR to remove dependent
columns, supports linear, Huber and soft-L1 losses, updates accepted Jacobians
with Broyden steps, and writes restartable checkpoints.

For parameter-dependent state identity, call
`solve_ram_one_top_k_contracted(..., return_state_vectors=True,
state_vector_energy_window_MHz=window)` and pass successive accepted solutions
to `track_ram_states_by_overlap`. Only near-degenerate clusters inside
`window` are retained. The fitter's `accepted_callback` commits a new tracking
reference after an accepted step; line-search trials must remain provisional.

The complete public CH3SH example is reproduced with:

```bash
python examples/lock/ch3sh_ram36_2019/import_cdms.py --check
python examples/lock/ch3sh_ram36_2019/extract_parameters.py --check
python examples/lock/ch3sh_ram36_2019/evaluate_fixed.py \
  --j-max 61 --retained-torsional-states 5 --workers 4 \
  --parameter-overrides \
  examples/lock/ch3sh_ram36_2019/published_refit_report.json --check
```

It covers 23,310 frequencies, 27,279 components, all 124 published parameters,
and `J<=61`. The rounded printed constants give RMS differences of 1.373 MHz
for unblended MW lines and 12.265 MHz for unblended FIR lines. Refining all 124
coefficients against the distributed calculated frequencies gives full
numerical rank, a 0.117 MHz held-out RMS, and independent unblended MW/FIR RMS
differences of 0.129/0.126 MHz. This passes the 0.35 MHz qualification
criterion. The data, hashes, extraction rules and diagnostics are documented in
`examples/lock/ch3sh_ram36_2019/README.md`.

Analytic multi-LAM Jacobians build parameter columns concurrently and evaluate
all Hellmann--Feynman diagonals in one compiled batch per `J`.  Profile this
path and its serial/parallel parity with:

```bash
python tools/validation/benchmark_lock_multi_lam_jacobian.py \
  --out lock-multi-lam-jacobian-performance.json \
  --workers 4 --repeats 2 --check
```

The recorded Apple arm64 run gives 1.42x for the two-coordinate Jacobian and
1.28x for the complete `J<=70` RAM solve and 21-parameter derivative set.  Both
comparisons have zero serial/parallel difference at printed precision.

## Output artifacts

| File | Schema | Contents |
| --- | --- | --- |
| `lock_lam_rotation_surface.npz` | `matrix.lock.lam_rotation_surface.v5` | Up to four DVR grids, product symmetries, potential, kinetic tensors, optional dipole, Watson, higher torsion--rotation, and spin-tensor surfaces |
| `lock_levels.json` | `matrix.lock.lam_rotation_result.v1` | Coupled energies, assignments, symmetry sectors and backend diagnostics |
| `lock_lines.csv` | `matrix.lock.lines.v1` | Frequencies, strengths, intensities and lower/upper assignments |
| `lock_workflow.json` | `matrix.lock.workflow.v1` | Paths, run bounds, schemas, backends and Hermiticity diagnostic |
| `spin-hyperfine.json` | `matrix.lock.spin_hyperfine.v1` | Electron spin, nuclear spins and body-fixed interaction tensors |
| `lock-spin-levels.json` | `matrix.lock.spin_hyperfine_result.v1` | Fine/hyperfine or LAM-contracted levels, mixed intensities, assignments, residuals and selected backends |
| `lock-fit.json` | `matrix.lock.spectral_fit_result.v1` | Fitted parameters, ranks, covariance, propagated uncertainties, residuals and outlier flags |
| `lock-fit-catalog.csv` | tabular | Observed/calculated values and propagated one-sigma prediction uncertainties |
| `lock-prediction.json` | `matrix.lock.predictive_catalog.v1` | Predicted hyperfine lines, intensities, covariance uncertainties and partition completeness |
| `lock-contracted-model.json` | `matrix.lock.contracted_rovib_model.v1` | TRINITY vibrational basis, state-specific rotors and retained polyad couplings |
| `lock-contracted-levels.json` | `matrix.lock.contracted_rovib_result.v1` | Rotation-polyad eigenlevels, parent assignments, purities and Hermiticity checks |
| `lock-field-model.json` | `matrix.lock.external_field_model.v1` | Field-free states, effective g values and reduced electric/magnetic moments |
| `lock-field-levels.json` | `matrix.lock.external_field_result.v1` | Stark/Zeeman levels resolved by laboratory-frame `M_F` |
| `lock-vector-field-levels.json` | `matrix.lock.noncollinear_field_result.v1` | Fully mixed arbitrary-vector Stark/Zeeman levels and residual diagnostics |
| `lock-rovibronic-model.json` | `matrix.lock.rovibronic_model.v1` | Contracted parity-adapted electronic/vibronic basis and effective interactions |
| `lock-rovibronic-levels.json` | `matrix.lock.rovibronic_result.v1` | Multi-electronic case-(a) levels and mixing assignments |
| `lock-variational-rovibronic.npz` | `matrix.lock.variational_rovibronic.v1` | Common contracted LAM, electronic, spin and angular-momentum operators |
| `lock-variational-levels.json` | `matrix.lock.variational_rovibronic_result.v1` | Variational block energies and Hermiticity/eigenpair residual diagnostics |
| `lock-unified-levels.json` | `matrix.lock.unified_result.v1` | Audited LAM, rotation, spin, hyperfine and external-field contraction |
| `lock-fit-residuals.svg` | figure | Residual diagnostic grouped by dataset |
| `lock-lam-fit.json` | `matrix.lock.lam_spectral_fit_result.v1` | DVR/LAM fit, overlap tracking and fitted surface parameters |
| `lock-ram-k-fit.json.gz` | `matrix.lock.ram_k_global_fit.v1` | K-dependent RAM contraction, global ladder assignments, 21-parameter Jacobian, covariance and line residuals |
| `lock-ram-k-diagnostic.json` | `matrix.lock.ram_k_high_j_diagnostic.v1` | Fourier/contraction convergence, E-partner degeneracy and high-J ladder diagnosis |
| `lock-ram-k-performance.json` | `matrix.lock.ram_k_performance.v1` | Compiled RAM kernel parity, serial/parallel timings and measured speedup |
| `lock-ram36-operator-registry.json` | `matrix.lock.ram36_operator_registry_validation.v1` | Hermiticity, reverse-order construction, time-reversal rejection and solver integration for table-driven RAM36 terms |
| `lock-ram36-fit.json` | `matrix.lock.ram36_fit_result.v1` | General nonlinear RAM36 fit, numerical rank, covariance, training and validation metrics |
| `lock-ram36-fit.checkpoint.json` | `matrix.lock.ram36_fit_checkpoint.v1` | Restartable scaled coordinates and accepted-iteration history |
| `qm-seed.json` | `matrix.lock.qm_seed.v1` | QM constants, Fourier surfaces and tensors with bounds and correlated uncertainty |
| `radical-operator-inventory.json` | `matrix.lock.calpgm_operator_inventory.v1` | Decoded CALPGM identifier fields and native operator families |
| `calpgm-aggregate-map.json` | `matrix.lock.calpgm_aggregate_map.v1` | Authoritative `nn` expansion, coupled angular momenta, nuclear permutation symmetry and `I_tot` parsed from `.fit` |
| `native-calpgm-levels.json` | `matrix.lock.calpgm_native_result.v1` | Reduced coupled-`F` CALPGM blocks, retained energies and eigensolver diagnostics |
| `native-calpgm-lines.json` | `matrix.lock.calpgm_native_catalog.v1` | Eigenvector line strengths, thermal intensities and relative intensities |
| `native-calpgm-fit.json` | `matrix.lock.calpgm_native_fit_result.v1` | Analytic tracked fit from explicit native level assignments and optional QM priors |
| `native-calpgm-fit.checkpoint.json` | `matrix.lock.calpgm_native_fit_checkpoint.v1` | Restart parameters and portable eigensolver subspace |
| `lock-ch3sh-ram36-performance.json` | `matrix.lock.ch3sh_ram36_performance.v1` | Cached-assembly and serial/parallel parity with measured speedups |
| `lock-multi-lam-jacobian-performance.json` | `matrix.lock.multi_lam_jacobian_performance.v1` | Batched compiled Hellmann--Feynman timing, response-column parallel speedup and Jacobian parity |
| `lock-ram-k-assignment-audit.json` | `matrix.lock.ram_k_assignment_audit.v1` | Global paired-ladder crossing audit and LOCK--BELGI frequency parity |
| `lock-ram-k-differential.json` | `matrix.lock.ram_k_differential_audit.v1` | Residuals by $J$, symmetry and torsional state, plus blind sextic-response diagnostic |
| `lock-ram-k-operator-tomography.json` | `matrix.lock.ram_k_operator_tomography.v1` | Exact blind Hellmann--Feynman response, fitted operator increments and nonlinear verification |
| `lock-scientific-suite.json` | `matrix.lock.scientific_qualification_suite.v4` | Cross-program, experimental, spin and multi-LAM qualification matrix |
| `lock-ram-k.checkpoint.json` | `matrix.lock.ram_k_fit_checkpoint.v1` | Restartable scaled coordinates, optimizer history, loss and Jacobian policy |
| `lock-ram-k-validation.json` | `matrix.lock.ram_k_reference_validation.v1` | Low-J or complete frozen-frequency parity and analytic-response checks |
| `lock-global-fit.json` | `matrix.lock.global_spectral_fit_result.v1` | Simultaneous multi-dataset and multi-isotopologue fit |
| `lock-effective-fit.json` | `matrix.lock.effective_fit_result.v1` | Rovibronic or field-dressed least-squares fit with covariance and state tracking |
| `lock-0.1.0rc8-manifest.json` | `matrix.lock.release_candidate.v1` | Frozen source, data, fit, checkpoint, schema and manuscript identities with numerical and build gates |

The normative machine-readable contracts are indexed by
[`matrix.lock.artifacts.v1.json`](../schemas/matrix.lock.artifacts.v1.json).
Surface v1 through v4 files remain readable; new calculations write surface v5.

The release candidate is verified without recomputing the expensive fits:

```bash
python tools/validation/freeze_lock_release_candidate.py --check
```

This recomputes every SHA-256 identity and checks the frozen BELGI, CH3SH and
scientific-suite acceptance values. Linux and macOS CI additionally rebuild
the native wheel and execute the full `J<=70` qualification.

## Validate the open-shell spin Hamiltonian

The HO2 fixture transcribes the constants and six assigned microwave
components of the `1_01 <- 0_00` multiplet reported by Chance et al. The
validation predicts the lines directly from those constants; LOCK performs no
fit:

```bash
python tools/validation/validate_lock_ho2.py --check
```

The committed report passes when the RMS calculated-minus-observed residual is
at most `0.10 MHz` and the largest absolute residual is at most `0.20 MHz`.
The present result is `0.0729 MHz` RMS and `0.1609 MHz` maximum. The fixture
records the conversion from the paper's tensor convention to LOCK's Cartesian
trace plus traceless representation.

A separate executable regression performs a real weighted fit of three
identifiable combinations to the same measured multiplet:

```bash
python tools/validation/fit_lock_ho2.py --check
```

For the larger 34-frequency Saito microwave set mirrored from the official
JPL SPFIT archive:

```bash
python tools/validation/fit_lock_ho2_saito.py --check
```

The fit report keeps the source URL and SHA-256 hashes. It uses the later JPL
rotational constants as fixed predictors and determines eight rigid
spin/hyperfine quantities.

The broader spin qualification, including an exact `S=1` limit, ZFS tensor
covariance, three-nucleus coupling-order invariance, equivalent-spin
multiplicities, intensity sums, and compiled/Python parity, is reproducible
with:

```bash
python tools/validation/validate_lock_qualification_suite2.py --check
```

## Reproduce the archived validation

The repository contains a compact fixture derived from DOI
`10.5281/zenodo.23365308`. Run the six-model methyl/VSPF validation with:

```bash
python tools/validation/validate_lock_zenodo.py \
  --out lock-zenodo-validation.json
```

A successful report has `"status": "pass"` and records the selected assembly
backend, source hashes and numerical errors.

The complementary inverse problem recovers four independent LAM surface
scales from 89 archived theoretical transitions:

```bash
python tools/validation/fit_lock_zenodo_lam.py --check
```

## Advanced spectral-fit contract

Fit assigned rotational, fine-structure, or hyperfine lines with experimental
uncertainties:

```bash
matrix lock fit-spectrum molecule.xyzin fit.json \
  --model spin-hyperfine.json \
  --out fit-result.json \
  --fitted-model fitted-spin-hyperfine.json \
  --fitted-xyzin fitted-molecule.xyzin
```

For a closed-shell molecule, omit `--model`; LOCK uses `#SPIN_HYPERFINE` when
present and otherwise creates a zero-spin model.  The smallest request is:

```json
{
  "schema": "matrix.lock.spectral_fit.v1",
  "n_values": [0, 1, 2],
  "variables": [
    {"name": "A", "path": "rotor.A_MHz", "scale": 1000.0, "lower": 0.0},
    {"name": "B", "path": "rotor.B_MHz", "scale": 1000.0, "lower": 0.0,
     "prior": {"value": 6000.0, "sigma": 20.0}}
  ],
  "observations": [{
    "label": "1_01-0_00",
    "frequency_MHz": 10000.123,
    "uncertainty_MHz": 0.020,
    "lower": {"N": 0, "two_J": 0, "two_F": 0, "Ka": 0, "Kc": 0},
    "upper": {"N": 1, "two_J": 2, "two_F": 2, "Ka": 0, "Kc": 1}
  }],
  "options": {"tracking": "overlap", "jacobian": "hellmann_feynman"}
}
```

Parameters omitted from `variables` remain fixed, so computed constants can be
used directly as theoretical predicates.  A `prior` lets a theoretical value
vary within its stated uncertainty.  Always inspect
`identifiability.identifiable_from_data`, the data rank, correlations, and
active bounds before using fitted uncertainties.  See
`docs/architecture/LOCK_SPECTRAL_FIT_DESIGN.md` for paths, tied variables,
blends, and numerical diagnostics.

## Predict a catalog from a fit

The fit result is self-contained. Generate a temperature-dependent line list
without copying constants into another input:

```bash
matrix lock predict fit-result.json \
  --dipole-debye 1.20 0.15 0.00 \
  --temperature-k 50 \
  --n-max 20 \
  --completeness-n-max 30 \
  --out lock-prediction.json \
  --csv lock-prediction.csv
```

Each predicted frequency carries a one-standard-deviation uncertainty from
the complete fit covariance and analytic Hellmann-Feynman derivatives. The
JSON also reports the partition-function fraction retained through `--n-max`,
estimated against the larger `--completeness-n-max` sum. Increase the latter
until the reported fraction is stable at the temperature of interest.

## Couple TRINITY polyads to LOCK rotation

TRINITY can export its deperturbed vibrational basis, state-specific rotational
constants and the actual Fermi or Darling-Dennison matrix elements as a
`matrix.lock.contracted_rovib_model.v1` handoff. LOCK adds rotation before
diagonalization, so vibrational mixing and intensity borrowing can change with
`J`:

```bash
matrix lock contracted-rovib lock-contracted-model.json \
  --j-max 20 \
  --temperature-k 100 \
  --out lock-contracted-levels.json \
  --lines lock-contracted-lines.csv
```

The Python handoff is
`matrix_rovib.write_lock_contracted_handoff(path, gvpt2, rovibrational)`.
It evaluates each basis-state rotor as
`B(v) = B(0) - sum_i alpha_i v_i` and preserves the off-diagonal polyad
Hamiltonian. Scalar couplings are admitted only between states of the same
vibrational symmetry.

## Stark and Zeeman levels

Resolve the field-free LOCK basis into laboratory-frame `M_F` blocks and
diagonalize collinear dc fields with:

```bash
matrix lock fields radical.xyzin spin-hyperfine.json \
  --n-max 8 \
  --dipole-debye 1.42 0.18 0.00 \
  --electric-field-v-cm 250 \
  --magnetic-field-t 0.002 \
  --field-model-out lock-field-model.json \
  --out lock-field-levels.json \
  --lines lock-field-lines.csv --temperature-k 20
```

Stark matrix elements use the resolved LOCK reduced dipoles, the
Condon-Shortley convention and exact rank-one angular factors. Zeeman shifts
generated by this command use the electron-spin Landé factor projected over
the actual mixed field-free eigenvectors; this is the weak-field diagonal
limit. The external-field model also accepts off-diagonal reduced magnetic
moments for stronger-field calculations. Electric fields are in `V/cm`,
magnetic fields in tesla, dipoles in debye and energies in `MHz`.
The line list resolves the laboratory spherical polarization
`q=-1,0,+1`, uses the field-dressed eigenvectors and normalizes populations
over the individual `M_F` levels.

For non-collinear fields, give Cartesian vectors. LOCK expands the complete
`M_F` manifold, retains all vector components and computes intensities for the
requested laboratory polarization:

```bash
matrix lock fields radical.xyzin spin-hyperfine.json \
  --n-max 8 --dipole-debye 1.42 0.18 0.00 \
  --electric-field-vector-v-cm 100 0 250 \
  --magnetic-field-vector-t 0.001 0.0005 0.002 \
  --polarization 1 0 0 --out lock-vector-field-levels.json \
  --lines lock-vector-field-lines.csv
```

## Multi-electronic rovibronic Hamiltonians

Use a contracted parity-adapted Hund case (a) model when several electronic
or vibronic components must be diagonalized together:

```bash
matrix lock rovibronic lock-rovibronic-model.json \
  --j-min 0.5 --j-max 30.5 \
  --out lock-rovibronic-levels.json \
  --lines lock-rovibronic-lines.csv --temperature-k 100
```

Each basis state carries explicit doubled `Lambda`, `Sigma` and `Omega`, its
parity, term origin, rotational constants and diagonal spin-orbit constant.
Interactions are tagged as `spin-orbit`, `lambda-doubling`,
`Renner-Teller`, `Coriolis` or `other`. Their coefficient can be constant,
proportional to `J(J+1)`, or multiplied by the exact case-(a) ladder factor.
Complex matrix elements are stored as real/imaginary pairs and Hermiticity is
checked for every `(J, parity)` block.
Explicit contracted body-frame transition moments produce case-(a)
Hönl--London factors before the mixed eigenvectors are applied, so intensity
borrowing across electronic and vibronic components is retained.

This interface represents a contracted effective Hamiltonian: electronic and
vibronic matrix elements come from an electronic-structure calculation or a
fit. It does not replace a variational electronic wavefunction calculation.

For Jahn--Teller or Renner--Teller problems that require the LAM,
electronic, spin and rotational angular momenta in one basis, TRINITY writes a
compact NPZ handoff with
`write_lock_variational_rovibronic_handoff`. It contracts the matrix-valued
diabatic surface and any derivative coupling with the retained ESALC-grid LAM
functions. LOCK then diagonalizes
`R = J - L - l - S` without selecting a Hund case:

```bash
matrix lock variational-rovibronic lock-variational-rovibronic.npz \
  --j-min 0.5 --j-max 12.5 --levels-per-block 80 \
  --assembly-backend matrix-free \
  --out lock-variational-levels.json \
  --lines lock-variational-lines.csv --temperature-k 20
```

The NPZ contains the contracted vibronic Hamiltonian, three components each
of electronic and LAM angular momentum, the rotational metric, electron spin,
and optional spin--orbit, spin--LAM, contracted internal hyperfine, transition
dipole, and finite-group symmetry operators. The JSON result records every
retained energy, irrep, nuclear-spin weight, Hermiticity defect, eigenpair
residual, assembly backend and diagonalizer. Non-Abelian projectors are applied
before the solve and their direct products filter transition components.
`hund_case_a_to_b_transform` is available for analysis of the resulting mixed
states.

The matrix-free path stores an exact eleven-term Kronecker expansion and calls
the installed C++17 matvec kernel. It avoids the full dense matrix when only a
small low-energy subset is requested. Dense BLAS is still preferable for small
blocks or a complete spectrum, so `auto` uses the factorized path only beyond
the configured threshold.

## Unified LAM, spin and field calculation

The `coupled` command carries one retained basis through LAM, rotation,
centrifugal distortion, electron spin, all nuclear spins and laboratory-frame
dc fields:

```bash
matrix lock coupled lock_lam_rotation_surface.npz radical.xyzin spin-hyperfine.json \
  --n-max 8 --lam-states 12 --levels-per-f 24 --workers 2 \
  --electric-field-v-cm 200 --magnetic-field-t 0.001 \
  --out lock-unified-levels.json \
  --lines lock-unified-lines.csv --temperature-k 10
```

The transformation to `M_F` blocks uses every retained field-free eigenvector.
The artifact records the LAM-state and per-`N` truncations, dipole source,
backend diagnostics and Hermiticity errors. A constant dipole may be supplied
with `--dipole-au` when the surface has no coordinate-dependent dipole.
When only the lowest part of each `F` block is needed, `--levels-per-f` enables
the matrix-free eigensolver automatically for blocks of dimension 512 or
larger. `--spin-matrix-free` forces that path for qualification, while
`--no-spin-matrix-free` forces dense assembly. Independent `F` blocks use the
number of threads selected by `--workers` and are returned in deterministic
quantum-number order.

## LAM and global fits

`matrix lock fit-lam` adjusts Fourier potential terms, DVR kinetic or
rotation-metric scales, and rho-coupling scales. State identity is followed by
maximum eigenvector overlap, so a selected state remains continuous through an
avoided crossing:

```bash
matrix lock fit-lam lock_lam_rotation_surface.npz lam-fit.json \
  --out lock-lam-fit.json \
  --fitted-surface lock_lam_rotation_surface_fitted.npz
```

Set `options.jacobian_scheme` to `analytic` to use retained/discarded LAM-basis
response followed by Hellmann--Feynman contraction.  The response space is
controlled by `basis_response_states`; independent parameter columns and `J`
blocks use `jacobian_workers` and `workers`, respectively.  Product Fourier
paths span every LAM coordinate.  For example,
`potential.fourier.cos,cos.3,3` fits a
`cos(3 q1) cos(3 q2)` coupling.  The same syntax followed by tensor indices
applies to `F`, `rho`, and `R`, for example
`rho.fourier.cos,constant.3,0.0.0`.  Existing spin surfaces accept
`spin.<surface-name>.scale`, so the same parameter contract carries anisotropic
spin-rotation, ZFS, quadrupole, electron-nuclear dipolar and nuclear spin-spin
surfaces into the LAM contraction.

The optional surface vector `pi2_rotation_MHz = [D_J, D_K, D_minus]` adds the
three anticommutators of the squared covariant LAM momentum
`sum_mu (p_mu-rho_mu.J)^2` with `J^2`, `Ja^2`, and `Jb^2-Jc^2`.
It accepts one to four LAM coordinates and uses the surface's own `rho` field.
`fit-lam` accepts `pi2.J.scale`, `pi2.K.scale`, and `pi2.minus.scale` when this
vector is present in the surface. The additive paths `pi2.J.MHz`,
`pi2.K.MHz`, and `pi2.minus.MHz` fit these coefficients directly, including
when the starting surface has no such vector.

Qualify the analytic two-coordinate response against a central-difference fit
with:

```bash
python tools/validation/validate_lock_multi_lam_response.py \
  --output lock-multi-lam-response.json --check
```

For dense internal-rotation spectra, selectors may replace `Ka,Kc` with a
persistent `state_id` and `reference_energy_MHz`. LOCK assigns all identities
within a `J`, torsional-symmetry, and `vt` sector at once, then reports the
chosen reference indices in `state_assignments`. Options
`assignment_label_degeneracy_MHz` and `assignment_label_prior_MHz` control the
soft label tie breaker for near-degenerate states; they do not prevent an
energy-supported label reassignment.

For linked constants across bands or isotopologues, a global request lists the
xyzin systems, datasets, and target mappings. Relative paths are resolved from
the request file:

```bash
matrix lock fit-global global-fit.json --out lock-global-fit.json
```

Contracted multi-electronic and Stark/Zeeman models use the same optimizer via
`fit-effective`. Variables are short JSON paths such as `states.0.B_MHz`,
`states.1.effective_g`, or `interactions.0.value_MHz.real`:

```bash
matrix lock fit-effective lock-rovibronic-model.json effective-fit.json \
  --out lock-effective-fit.json \
  --fitted-model lock-rovibronic-model-fitted.json
```

The Jacobian is formed from exact Hamiltonian derivative operators and
Hellmann--Feynman expectation values. Eigenstates are assigned by maximum
overlap with the starting calculation, including through avoided crossings.
The result reports covariance, numerical rank, singular values, weighted
statistics, and a complete observed/calculated line table.

Global fits may label observations as `training` or `validation`, share targets
between states or isotopologues, impose theoretical fixed values or Gaussian
priors, and apply Dunham reduced-mass scaling. The result reports training and
validation statistics separately, including propagated predictive coverage.
The schemas indexed by `matrix.lock.artifacts.v1` define the advanced LAM,
global, and effective-Hamiltonian request forms. They are intended for scripted
studies; routine fits use the CSV and KEYMAKER workflow.

### Refinement from QM constants, surfaces and tensors

A `matrix.lock.qm_seed.v1` file stores every theoretical value with its path,
uncertainty, optional bounds and covariance. Build a deterministic blind LAM
fit request with:

```bash
matrix lock qm-seed qm-seed.json assigned-lines.json \
  --validation-fraction 0.2 --workers 8 --out qm-lam-fit.json
matrix lock fit-lam lock_lam_rotation_surface.npz qm-lam-fit.json \
  --out qm-lam-fit-result.json
```

The split depends only on the line label and seed fingerprint, never on the
measured frequency. The fit uses analytic LAM response, overlap tracking,
robust loss and Gaussian QM priors. RAM36 callers can pass the same correlated
priors through `qm_seeded_ram36_priors`.

The optional `predicates` array adds MORPHEUS-style soft theoretical
conditions. A predicate selects fitted parameters by `path_pattern`, for
example `R.*.*.scale`, and supplies a theoretical uncertainty. When `value`
is omitted, every matched path keeps its own QM value as the predicate center.
Set `use_as_prior: false` on a parameter when the predicate should be the only
theoretical residual for that parameter. The generated fit artifact expands
every glob to exact paths; the result reports the fitted value, standardized
residual and total predicate chi square. A complete measured 2-methylfuran
input is provided in `examples/lock/qm_seeded_refinement/qm_predicates_seed.json`.

KEYMAKER exposes the same path in **LAM and internal rotors**: select the QM
seed and assigned observations, choose the blind validation fraction, and use
**Build fit from QM predicates**.

### Native CALPGM operator inventory

Decode every signed SPFIT parameter identifier, including spin, vibronic,
Fourier, projection and ratio-constraint fields, without running SPFIT:

```bash
matrix lock inspect-calpgm radical.par --out radical-operator-inventory.json
matrix lock map-calpgm radical.fit --out calpgm-aggregate-map.json
```

LOCK builds complete rotation--spin--vibronic matrices natively and records
component-level support for every term. Spin factors are generated by a
general tensor-replacement algorithm for every `TYP` below 80, arbitrary spin
quantum numbers and any declared one- or two-spin identifiers. The public CH3O
model exercises 38/38 complete native matrices; all are finite and Hermitian.
Reproduce the gate with:

```bash
python tools/validation/validate_lock_ch3o_native_operators.py --check \
  --out ch3o-native-operators.json
```

Solve a spinful parameter file in the reduced coupled-`F` basis and write
eigenvector-based intensities with:

```bash
matrix lock native-calpgm radical.par --fit-file radical.fit \
  --f-max 20 --n-max 18 --levels-per-block 48 \
  --workers 4 --checkpoint radical-workspace.npz \
  --dipole-debye 1.2 0.0 0.3 --temperature-k 20 \
  --lines radical-lines.json --out radical-levels.json
```

`--checkpoint` is both an input and an output. A repeated command resumes from
the saved invariant subspaces. For spinful models the runtime contracts the
space-fixed angular-momentum chain with Wigner coefficients before assembly;
only the signed-`K`, vibronic and aggregate coupling labels remain in each
`F` block. Exact GETMASK sectors are diagonalized separately, Wigner 3-j/6-j
contractions use the compiled extension when available, and independent
sectors use the deterministic worker pool. Hamiltonian application and
Hellmann--Feynman derivatives operate directly on sparse reduced subblocks.
Spin-free models retain ordinary `J` blocks.

The native fitter accepts simpler explicit level selectors and QM predicates:

```bash
matrix lock fit-calpgm-native radical.par native-fit-request.json \
  --fit-file radical.fit \
  --checkpoint native-fit.checkpoint.json --out native-fit.json
```

Each spinful observation uses `lower: {F, level}` and `upper: {F, level}`;
spin-free requests use `J`. The request
may contain `qm_seed`, Gaussian `priors`, robust `loss`, parameter `scales`,
parallel settings, explicit convergence tolerances, and algebraic
`ratio_constraints`. Ratio constraints are propagated through the analytic
Jacobian, so a dependent constant is never optimized as an independent
degree of freedom. QM predicates use the same path patterns for rotational,
torsional, vibronic, fine and hyperfine tensors; they can seed a calculation
without becoming priors, or add their stated uncertainties as residuals.
An unresolved line uses `components`, each containing
`lower`, `upper`, and an optional positive `weight`; LOCK normalizes the
weights and fits the weighted calculated frequency exactly as SPFIT does.
If the checkpoint exists, both parameters and retained
subspaces are restored, so continuation starts from the last accepted result.
The result contains the covariance and correlation matrices, numerical rank,
condition number, the five weakest parameter combinations, per-parameter
standard errors, chi square, reduced chi square and every observed-minus-
calculated residual. A missing rank is reported rather than hidden; for
example, transition frequencies alone cannot determine an additive energy
origin.

Native catalogs report the integrated absorption intensity in the SPCAT/JPL
unit nm2 MHz, its base-10 logarithm, the supplied partition function and the
partition function evaluated from retained LOCK levels. The coupled-`F`
electric-dipole operator uses the CALPGM Wang phases and Wigner recoupling for
the `a`, `b` and `c` axes. An external partition function can be supplied for
an absolute SPCAT comparison; otherwise LOCK evaluates it consistently from
the solved blocks.

The molecule-independent gate covers 794 tensor cases, four unrelated spin
systems, and every `TYP=0..79`; the public CH3O inventory contains 970
physical transitions and 1019 distinct physical aggregate states:

```bash
python tools/validation/validate_lock_calpgm_general.py \
  --out lock-calpgm-general.json --check
python tools/validation/benchmark_lock_calpgm_runtime.py \
  --out lock-calpgm-runtime.json --check
```

LOCK now reads the authoritative aggregate table from the CALPGM `.fit` file,
expands every `N,K,v,nn,F` label into its coupled angular momenta, nuclear
permutation symmetry and `I_tot`, builds the corresponding signed-K F-block
basis, and projection-sorts mixed eigenvectors with CALPGM's greedy IDIAG
`ORDBLK` rule. The bridge converts all 970 physical CH3O components to the
explicit level selectors used by the analytic native fitter and collapses
them to 629 measured unresolved features. The complete native calculation
assigns every component: the component residual RMS is 0.181317 MHz and the
SPFIT-weighted feature RMS is 0.097649 MHz. The latter agrees with the
0.097572 MHz SPFIT value within the precision of its printed calculated
frequencies. The qualification remains fail-closed if a level is missing or
the requested RMS limit is exceeded. `--n-max` decouples the requested
rotational extent from the finite `KMAX` printed in an SPFIT artifact. When
the signed-K working space is larger than GETQQ, LOCK uses a rectangular
column-orthonormal symmetry transform. The CH3O gate therefore reproduces all
3,148 SPCAT frequencies and intensities through `F=19`, with zero unmatched
lines, frequency RMS `2.872e-5 MHz`, and log-intensity RMS `2.875e-5`.
At `F=12`, the two 400-state symmetry
sectors reproduce the unsplit 800-state spectrum within
`6.4e-8 MHz` and reduced the measured dense diagonalization time by 2.54-fold.
Equivalent-nucleus Fourier contractions accept cyclic sets and arbitrary
individual spin quantum numbers. When total spin and cyclic symmetry occur
more than once, `nuclear_spin_multiplicity` selects a deterministic orthonormal
projector vector; an out-of-range index is an input error. Optional
`nuclear_spin_groups` metadata records several equivalent or inequivalent
groups, while the general explicit coupling paths retain every intermediate
angular momentum for interactions between groups.
The finite-group API also constructs explicit product-spin permutation
matrices and orthonormal irrep bases. Multiple equivalent sets combine by
Kronecker product; a singleton set represents an inequivalent nucleus.

Repeated native solves reuse immutable compiled operator and Wigner blocks.
Parallel block execution limits BLAS to one thread by default, preventing
worker-level parallelism from being multiplied by hidden BLAS threads. Use
`blas_threads` only when a measured workload benefits from another setting.
The reproducible scaling benchmark records cold compile-plus-solve and warm
cached-solve times separately:

```bash
python tools/validation/benchmark_lock_calpgm_scaling.py \
  --out lock-calpgm-scaling.json --check
```

### Coupled and field examples

`examples/lock/multi_lam_spin` combines two coupled threefold LAMs with
electron spin, two nuclear spins, quadrupole, zero-field splitting, dipolar
couplings and hyperfine intensities. `examples/lock/noncollinear_fields`
demonstrates simultaneous arbitrary-vector Stark and Zeeman fields and
polarization-resolved intensities.

## Literature qualification regimes

The reproducible literature-regime suite is run with:

```bash
python tools/validation/validate_lock_literature_regimes.py --check
```

It covers five distinct molecular limits. The four measured 18-cm lines of OH from the
JPL catalog are fitted as a closed term-value network. The CCN case fits the
published bending-band origin and checks the exact two-state Renner--Teller
limit at the reported coupling scale. The CH3CO case realizes the reduced
spin--torsion Hamiltonian of Coudert *et al.* in the LOCK Fourier DVR and
compares it with an independently assembled momentum-basis matrix. Published
ClCN constants exercise two inequivalent quadrupolar nuclei and verify that
reordering the coupling tree leaves the spectrum invariant. Dimethyl ether
exercises the full order-36 nuclear-permutation representation with top exchange,
its 64-function spin basis, and the action on a finite torsion-Fourier x `|J,K>`
state basis with character projectors. The group is built from supplied nuclear
permutation generators, and the test validates its defining relations. The
DMTP benchmark recovers the 158 assigned entries of the primary Table S5 for
2,5-dimethylthiophene, retaining the source's one footnoted observation outside
the published fit. The production solver now constructs the exact G36
primitive DVR action from the validated Fourier representation, contracts it
with the retained LAM eigenvectors, and labels the resulting non-Abelian
blocks. Dipole selection rules use the same character table. The existing DMTP
refinement predates this final G36 projection and therefore remains a separate
two-LAM spectral qualification. The public
CH3O Supporting Information adds a complete 970-transition radical stress
test. `matrix lock fit-calpgm` preserves its aggregate `N,K,v,nn,F` labels and
drives an official SPFIT executable through a versioned external compatibility
artifact. In the current split, 559 nonzero records at or below 371 GHz predict
411 higher-frequency records. The artifact explicitly sets
`native_lock_hamiltonian` to false because that recorded fit predates the
native 38-operator assembler and still executes the external compatibility
backend.
An independent LOCK HO2 fit predicts six excluded lines. Reproduce both with
`python tools/validation/validate_lock_radical_blind.py --check`.

The expanded baseline, including production G36 projection, the
multidimensional SMITH--LOCK tunneling contract, three frozen QC-to-fit cases,
cross-program comparisons, and performance parity, is checked with:

```bash
python tools/validation/qualify_lock_reference_scope.py --check
```

The public dimethyl-ether CDMS catalog can be audited after downloading tag
046514 as `c046514.cat`:

```bash
python tools/validation/audit_lock_dme_cdms_catalog.py c046514.cat --check
```

This checks the file hash, 45,654-record count, `J=80` limit, Pickett quantum
labels, and the AA/EE/EA/AE designation domain. CDMS distributes calculated
catalog frequencies in this file, so the audit does not report them as an
independent fit to observed transitions.

Multidimensional nonperiodic models use
`matrix_smith.build_curvilinear_tunneling_manifold` followed by
`matrix_rovib.curvilinear_tunneling_manifold_surface`. The SMITH artifact
retains the full kinetic metric; off-diagonal elements are retained when LOCK
constructs the product DVR. `select_tunneling_subspace` ranks transverse modes
by curvature overlap and softness and records the decision numerically.

## KEYMAKER panel

Open **Rotational spectroscopy** in KEYMAKER. The LOCK area is split into three
short tabs:

- **Fit assigned lines** accepts a CSV, TSV, JSON, or SPFIT `.lin` table and a
  comma-separated list such as `A, B, C, DJ, EPS, aF:H`.
- **Predict** consumes the fit report and asks only for the three dipole
  components, temperature, and maximum rotational quantum number.
- **Spin, fields, electronic states** runs Stark/Zeeman spectra, contracted
  rovibronic spectra, the common variational NPZ model, or an
  effective-Hamiltonian fit. The variational action maps directly to
  `matrix lock variational-rovibronic`.

All buttons construct the public `matrix lock` commands shown in this guide and
submit them through the normal KEYMAKER job runner.

### LOCK Studio to MORPHEUS

The **MORPHEUS** tab in LOCK Studio combines native spectral fits for the parent
and substituted isotopologues. For every row, provide the isotope substitutions
and the vibrational correction with its source. The three uncertainty overrides
are needed only when the LOCK fit does not determine a positive uncertainty for
all of A, B and C. The generated observation file is accepted directly in the
MORPHEUS window.

The equivalent command-line sequence is:

```bash
matrix lock morpheus-handoff lock_morpheus_handoff_request.json \
  --out morpheus_observations.json
matrix semiexp --xyzin molecule.xyzin \
  --observations morpheus_observations.json \
  --outdir morpheus-fit --coordinate-model gic
```

The handoff derives A, B and C from each fitted LOCK rotor, propagates the fit
covariance through shared or constrained variables, and records the complete
3 by 3 covariance in both the observation and `lock_provenance`. MORPHEUS uses
that block for correlated generalized least squares, whitening both residuals
and Jacobian. Diagonal σ values remain present for older readers and reports.

The covariance is persisted in `#ISOTOPOLOGUES` as `COVARIANCE_MHZ2`, so a
project reopened from `xyzin` reproduces the same objective. MORPHEUS writes
`semiexp_observation_covariance.csv` with the covariance rank, eigenvalue range,
condition number, largest correlation and whitened chi-square contribution for
each isotopologue. It also writes `semiexp_rotational_constants.svg`; the
MORPHEUS desktop panel displays this plot and the observed/calculated table.
LOCK Studio's MORPHEUS tab can open that panel directly.

The distributed H2O/HDO/HOD qualification generates six assigned rigid-rotor
transitions per isotopologue, performs three independent native LOCK fits,
projects each full fitted covariance into A/B/C space, and passes the resulting
typed observation set to MORPHEUS. It compares diagonal and correlated
MORPHEUS fits and verifies persistence, diagnostics and the response of fitted
parameter uncertainties:

```bash
python tools/validation/validate_lock_morpheus_correlated.py --check
```

Its versioned result is
`docs/reports/lock_morpheus_correlated_water_20261017.json`. The molecular data
are the existing reproducible MORPHEUS water example. The assigned frequencies
are generated from its constants with deterministic perturbations below their
declared uncertainties, so this is a numerical workflow qualification and not
an experimental water determination.

The effective-fit Jacobian is evaluated in batches. Sparse derivative operators
use the installed C++17 kernel; numerical parity and current-host timing can be
recorded with:

```bash
python tools/benchmarks/benchmark_lock_hf_kernel.py --check
```

## Fourier torsions and general J,K contraction

Periodic coordinates now use Fourier harmonics by default. Nonperiodic
coordinates retain their DVR boundary conditions; a mixed model uses a hybrid
Fourier--DVR space. This is a representation of the same quadrature Hamiltonian,
including coordinate-dependent kinetic tensors and quartic momentum operators.
Translation sectors are assembled before diagonalization, without constructing
a full primitive momentum matrix. Small sectors use the compiled LAPACK kernels;
large low-root problems use FFT applications with ARPACK.

Surface quadrature and wavefunction truncation are separate controls. For two
periodic coordinates, for example:

```bash
matrix lock lam-rotation surface.npz --out levels.json \
  --j-max 20 --lam-states 180 --primitive-basis fourier \
  --fourier-cutoffs 15 9 --k-contraction-states 12
```

`--fourier-cutoffs` gives the maximum absolute integer harmonic on each axis.
`-1` retains the full axis; use it for nonperiodic axes. In the Python API and
fit JSON, use `None`/`null` instead. Leaving all cutoffs unspecified retains the
complete Fourier space of the input quadrature. A cutoff never changes the
sampled potential or kinetic tensors. Increase both the quadrature and the
harmonic cutoffs independently to check convergence and aliasing.
`--primitive-basis dvr` selects the original grid solver for a comparison.

`--k-contraction-states` is optional. It selects that many low functions per K
and translation sector from the diagonal-K block of the **complete declared
Hamiltonian**, completing degeneracies at the boundary. All remaining K
couplings, generic operator words and distortion terms are projected into this
space. The same procedure supports any number of LAM coordinates allowed by
the solver, any rotational representation, and non-Abelian molecular actions.
With a supplied full molecular group, the selected span is closed under every
group operation before reduction. This closure may increase the dimension.
Returned eigenvectors are expanded into the common LAM/rotation space, so state
tracking, dipole intensities and hyperfine consumers retain their usual inputs.

There are three independent convergence controls: Fourier cutoffs, retained
J=0 LAM states (`--lam-states`), and retained functions per K. Increase each at
fixed physical parameters and compare assigned transition frequencies before
accepting a fit. A smaller residual alone does not establish basis convergence.

For spectral fitting, use the same controls in `options`:

```json
{
  "primitive_basis": "fourier",
  "fourier_cutoffs": [15, 9],
  "k_contraction_states": 12,
  "jacobian_scheme": "analytic"
}
```

When the J=0 core is fixed (including fits of generic `operator.*` coefficients),
the J,K contraction is frozen at the reference parameters throughout the fit.
Hellmann--Feynman derivatives are then derivatives of a fixed variational
subspace, with no omitted basis derivative. The result and checkpoints record
that reference. Fits changing the J=0 potential or kinetic tensor rebuild the
J,K contraction and require `forward` or `central` numerical derivatives;
requesting an incompatible analytic or hybrid derivative raises an error.

Declared translation symmetry is checked against the potential, kinetic and
rotation fields. Incompatible fields raise an error rather than losing their
matrix elements during sector reduction. Full molecular permutation--inversion
operations remain available independently of these commuting translations.

To resume a fit using its original frozen J,K basis, copy the checkpoint's
`k_contraction_reference_values` into the new request's `options` alongside
`k_contraction_states`. The optimizer can start at the latest fitted values;
the contraction is reconstructed at the saved reference, so resuming does not
change the objective function.

The matrix-free primitive, rotational and hyperfine solvers also check the
lowest root in the orthogonal complement of the computed Ritz span. A low
residual alone cannot detect an omitted degenerate state. A lower omitted root
is inserted and the Ritz problem is solved again, without assuming its
multiplicity or changing any physical coefficient.

A reproducible performance and convergence example is provided by
`examples/lock/benchmark_fourier_contraction.py`; it records model parameters,
operator manifest, source hashes, retained dimensions and eigenvalue errors at
each truncation. Absolute timings depend on the host and concurrent workload.

An ORACLE full molecular action is the primary symmetry contract when present.
Independent legacy translation labels are not supplied simultaneously with
that contract: full molecular operations can exchange their components. Both
S3 and G36 actions are covered by the J,K contraction regression checks.

### Statistical convergence of LAM fits

For linear residual loss, LAM fits now audit the final solution in uncertainty
units. The fitter solves the bounded linearized least-squares problem for the
whitened residual vector, including the training rows, parameter priors, and QM
predicates. Validation rows are excluded. Jacobian columns are equilibrated
before an SVD, so a change of coefficient units does not change the decision.

The default `audit` mode retains the selected optimizer but requires the
statistical check before reporting a converged, full-rank fit. A solver `ftol`
or `xtol` exit with a remaining statistical correction is reported as `stalled`
in `convergence.termination`, with top-level status `failed`. Exhausting the
budget is `evaluation_limit`. A small RMS change is not a convergence test.

To stop directly on statistical stationarity, use:

```json
"options": {
  "method": "gauss_newton",
  "loss": "linear",
  "convergence": {
    "mode": "statistical",
    "joint_tolerance": 0.1,
    "line_tolerance": 0.01
  },
  "linearization_path": "fit.linearization.npz"
}
```

The joint tolerance bounds the Euclidean norm of the predicted change in all
whitened rows. The line tolerance bounds each predicted training-frequency
change in experimental sigma units. These are configurable numerical accuracy
budgets, not significance-test thresholds or goodness-of-fit criteria. Rank
deficiency prevents certification. Active physical bounds enter the linear
subproblem explicitly. The result records the predicted correction, rank,
linearized chi-square reduction, and stopping classification.

`gauss_newton` uses an SVD-equilibrated step with an Armijo line search; it
requires linear loss and statistical mode. The existing `trf` and `dogbox`
methods also accept statistical mode. Robust losses retain `solver` mode,
because their objective is not the quadratic whitened-residual norm used by
this diagnostic. Explicit `solver` mode retains legacy solver stopping rules.

The optional compressed linearization contains the residual, Jacobian,
parameter vector, bounds, and data-row count, with a SHA-256 digest in the
result. It permits independent reproduction of the convergence assessment.
`examples/lock/audit_lam_checkpoint.py` reads the saved surface, request, and
checkpoint, preserves the original frozen J,K reference, and defaults to one
residual evaluation. `examples/lock/qualify_lam_checkpoint.py` separately checks
restart reproducibility, directional derivatives, removal of the J,K
contraction, internal-basis enlargement, and periodic quadrature refinement
for frozen affine-operator fits. Neither utility rebuilds a molecular model
from its name.

### Shared SVD trust-region optimizer

`options.method = "trust_region"` uses the More--Hebden SVD kernel shared with
MORPHEUS through `matrix-numerics`. It requires `loss = "linear"` and
`convergence.mode = "statistical"`. Its parameter metric is the declared
variable scales, so the dimensionless step is `delta(parameter) / scale`.
Changing parameter units and the corresponding scales leaves the calculation
unchanged. `initial_trust_radius` defaults to 1 in that metric.

The solver compares actual and predicted decreases of the full objective,
including priors and QM predicates. It shrinks or enlarges the radius and
reuses the same Jacobian after rejected steps. Bounds enter the linear
subproblem; an infeasible completed step is not simply clipped to satisfy
those bounds. The same statistical stationarity test remains authoritative.

`iteration_trace_path` optionally writes an atomic JSON trace after each trial,
including acceptance, actual/predicted reduction, their ratio, damping, and
old/new trust radii. The trace is also included in the result's optimizer
record. `examples/lock/audit_lam_checkpoint.py --method trust_region` preserves
the original frozen contraction and state identities when continuing a saved
fit; `--max-nfev` imposes a finite residual-evaluation budget. Its `.iterations.json`
sidecar allows progress inspection before the final result is written.

The MORPHEUS adapter preserves its original residual sign and result type.
Frozen pre-extraction kernel results and both spectroscopy and structural-fit
regression tests qualify the shared implementation. This extraction introduces
no dependency from LOCK to MORPHEUS.


### Complete LM restart and saved-fit diagnostics

A `trust_region` checkpoint now includes `optimizer_state` with schema
`matrix.lock.lm_optimizer_state.v1`: accepted parameter values, parameter paths,
scales, bounds, trust radius, and More--Hebden damping. The audit continuation
utility restores it automatically. Values, registry, bounds and metric must
match the request; incompatible state is rejected. Old checkpoints remain
readable and start with the explicitly requested initial radius. A marginally
improving but rejected trial is never given the accepted point's optimizer
state. Constant-model restart tests compare every accepted and rejected step
against an uninterrupted calculation.

`examples/lock/analyze_lam_fit.py --request fit.request.json --result fit.json
--output residual_analysis.json --figure residuals.pdf` groups residuals by
training/validation role, upper J/Ka, torsional symmetry and rotational branch.
It records extreme standardized residuals, parameter correlations, conditional
standard errors, weak singular directions and shifts from QM predicates.
This is descriptive analysis: no observation is removed and no Hamiltonian
term is selected or fitted by this utility.

### Nonlinear identifiability and prospective prediction

`examples/lock/diagnose_lam_identifiability.py` accepts `--surface`, `--request`,
`--checkpoint`, and `--output`. It requires a statistically stationary saved
fit and uses analytic Jacobians, conditional linearized warm starts, and the
same trust-region solver for exact fixed-coordinate nuisance fits. It checks
both sides at one conditional standard error for the most QM-sensitive
coefficients and reoptimizes after halving/doubling all QM widths. Completed
points can be reused only with matching source hashes. These penalized local
profiles do not automatically constitute calibrated confidence intervals.
The optional `postfit_diagnostic` Python callback of
`fit_lam_assigned_spectrum` receives the residual/Jacobian functions and declared
parameter bounds/scales; its probes cannot overwrite the reference checkpoint.

`examples/lock/freeze_lam_predictions.py` freezes high-J R-branch candidates
beyond every observation in the development request. It uses unit-axis line
strengths, a factorized dipole contraction, explicit native-state identities,
and an expanded-basis check. It rejects overwriting its output. Degenerate
symmetry channels may not be distinct measured lines; no prospective accuracy
is claimed until independently assigned new experimental data are supplied.

`examples/lock/verify_clean_install.py` creates a new virtual environment,
builds the four LOCK core packages from source, checks both native extension
paths, and replays a saved fit. `--constraints` pins third-party runtime
versions. Its host identity, dependency versions, module paths and frequency
comparison distinguish an isolated local test from a test on another machine.

### Mixed Fourier--sine weak forms

For a periodic rotor coupled to confined coordinates, use
matrix_rovib.fourier_sine_lam_surface with physical bounds, basis counts,
independent quadrature counts, boundary flags and sampled analytic fields.
Periodic counts are odd, retaining conjugate Fourier partners. Confined
axes reuse matrix_dvr.sine_galerkin and Gauss quadrature with more points
than sine functions. Fields include the full positive F metric, rho, R,
potential and the optional geometric scalar in the flat-measure convention.

The constructor returns the standard LAMRotationSurface. Save it using
write_lam_rotation_surface and call solve_lam_basis or solve_lam_rotation
with primitive_basis="fourier-sine" (auto recognizes its metadata).
The usual workflow and CLI accept the same representation. The basis
stores weighted eigenfunctions and their first and second derivative
values. Thus the typed rotational operators and scalar dipoles use the
same quadrature as the internal weak-form Hamiltonian. cut_product_count
uses the existing energy selection within each cyclic symmetry sector.
The surface fingerprint includes the quadrature and basis definitions.
Fit-independent reuse requires the same physical surface.

The supported typed operators include variable-metric kinetics, mixed
derivatives, quartic kinetic surfaces, linear rotation--LAM coupling,
quadratic rotation, centrifugal distortion and the typed higher-order
momentum--rotation surfaces. Explicit general operator words, PI grid
actions and moving-core reprojection require quadrature transport and
raise a diagnostic in this path. A scalar geometric correction is supplied
by its existing producer. No new electronic points are generated.
