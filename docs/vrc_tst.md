# Variable reaction coordinate transition-state theory

`matrix-kinetics` provides a canonical VRC-TST integrator and adapters to the
existing nano-MATRIX owners. Install `matrix-kinetics[vrc-tst]`; the command is
`matrix-vrc-tst request.json result.json` (also
`python -m matrix_kinetics.vrc_cli`). Numerical production runs belong on Oracle
or MAC-STUDIO, with resource budgets authorized through the existing workflow.

## Automatic coordinates and attachment points

The default command path requires **no user-supplied pivots**. ORACLE defines
attachment endpoints (atoms or structural sites), fragments, primitive
provenance and complete symmetry orbits. SMITH supplies their nonredundant
ESALC-I combinations and frozen reference axes. `compile_oracle_smith_surfaces`
consumes these existing records; it does not perceive chemistry, rebuild
symmetry or choose a new set of coordinates. Only the surface-distance search
interval and the numerical budget are supplied to the VRC driver.

The compiler derives the internal pivot vectors from those endpoints relative
to the fragment COMs, preserving their original axes. It retains all distinct
symmetry-related contacts, combines only exactly co-located geometric facets,
and never multiplies an orbit's flux a second time. The atom order is mapped
back to the existing ZAFF artifact automatically. An ORACLE geometry fingerprint
prevents stale structural-site positions from being combined with a different
SMITH reference frame.

SMITH's sparse analytic Wilson matrix is evaluated once to check that the
retained ESALC-I span contains every physical rigid relative motion, modulo
global translation and rotation. This uses only tall 3N-by-6 matrices, not a
dense Cartesian projector. Mixed symmetry-adapted combinations are retained;
a contact primitive need not survive as an independent ESALC. The binding
provides `esalc_values` through SMITH's own evaluator and preserves each
combination and irrep in the result. LINK's existing quaternion pose realization
is reused for GA/MC exploration. In flux quadrature, direct relative-quaternion
integration evaluates the exact invariant surface measure of this compiled
coordinate system without rebuilding a Wilson matrix at every orientation.

This automatic use of chemical attachment information and retained interfragment
coordinates is a central part of the implementation, rather than a manual pivot
setup hidden in an input generator. Explicit pivot input is available only via
`coordinate_mode="explicit-pivots-reference"` for analytic reference tests.
If attachment information is absent, it must be supplied by ORACLE's established
workflow; the kinetic integrator never invents reactive sites.

## Owners and workflow

| Operation | Existing owner | VRC interface |
|---|---|---|
| Chemical perception, fragments, electronic record | ORACLE | Preserve the original fragment identities, charges and spin assignments |
| Internal/fragment coordinate definitions | SMITH | Frozen coordinate contract supplied to LINK |
| Geometry reconstruction | LINK | `run_link_pose_exploration`, direct rigid pose realization without a Wilson matrix |
| Genetic algorithm (GA), Monte Carlo (MC) | SENTINEL | `run_exploration`, existing strategies and restart states |
| Molecular dynamics (MD) | MIFUNE | `run_dynamics_exploration`, existing configured trajectory workflow |
| ZAFF construction/refinement | ARCHITECT | Existing native PES fit workflows; `fit_zaff_capture_residual` for acquired radial E/G/H jets |
| ZAFF energy/analytic force evaluation | ARCHITECT | `ZaffInteraction`, energy-only batches and MIFUNE analytic-force adapter |
| Surface flux, uncertainty, variational selection | KINETICS | `CanonicalVRC.estimate` and `.variational_search` |

1. Preserve the existing ORACLE/SMITH data. Declare two separated fragments and
   their electronic asymptote. A ZAFF field for the combined atom list must
   contain the relevant interfragment interactions.
2. GA/MC searches locate accessible approach geometries and candidate pivot
   regions. MD tests accessibility and identifies possible recrossing paths.
   These exploration samples do not replace a normalized flux quadrature.
3. Refine ZAFF using acquired electronic data through ARCHITECT. Fit only the
   residual relative to its prior; retain independent excluded configurations.
   The VRC adapter launches no electronic calculations and never enlarges an
   approved acquisition budget. Use full Cartesian E/G/H native fitting for a
   general surface; the capture adapter is specifically a radial/angular
   residual fit, not a replacement for the general fitter.
4. Integrate the flux on a finite family of pivot surfaces. Search with common
   random numbers, then reevaluate each selected surface using independent
   production scrambles. Multiple target temperatures reuse the same energies.
5. Report sampling error, refinement change, the finite search domain and any
   boundary optimum separately from the accuracy of the fitted potential.

`run_exploration` accepts the existing SENTINEL configuration for ordinary GA
or random-walk MC and a LINK geometry map. It saves each completed cycle and
checks potential, coordinate and configuration identities before restart. Its
`cycles` argument is a total horizon. Advanced biased/force-guided or multiobjective
sampling continues through the existing LINK–SENTINEL protocol rather than
silently discarding its extra data. The MD adapter accepts the existing MIFUNE
configuration, state file and checkpoint, including `resume=True`.

## Analytic momentum integral

The canonical route treats two rigid fragments with classical relative
translation and rotation. The energy/total-angular-momentum route retains
semiclassical mechanical J shells and integrates the complete locked inertia,
including fragment rotation and orbital motion. It supplies N(E,J) to the
existing pressure-dependent master equation. Internal quantum spectra,
electronic weights and the common energy origin are explicit inputs, counted
once. GA and MD exploration are not statistical flux measures or recrossing
coefficients.

Let `R` be the relative center-of-mass displacement, `O_A,O_B` the body rotations,
and `p_A,p_B` pivot vectors relative to each fragment's center of mass. A facet is

\[
s=|R+O_Bp_B-O_Ap_A|=d,\qquad n=(R+O_Bp_B-O_Ap_A)/d.
\]

For fixed rotations, `R=d n-O_B p_B+O_A p_A`; integration of the delta function
in COM space contributes exactly `d² dΩ`. Write `r_X=O_X p_X`, reduced mass `μ`
and Cartesian inertia tensors `I_X`. The inverse normal mass is

\[
a(q)=\mu^{-1}+
(r_A\times n)^T I_A^{+}(r_A\times n)+
(r_B\times n)^T I_B^{+}(r_B\times n).
\]

The inertia pseudoinverse retains physical rotations only. Pivots on a linear
fragment must lie on its axis; atomic pivots are at their COM. The positive
normal-velocity average is analytic:

\[
\langle\dot s\,\Theta(\dot s)\rangle_p
=\sqrt{k_BT\,a(q)/(2\pi)}.
\]

Consequently the canonical bimolecular surface rate is

\[
k(T;d)=4\pi d^2\left\langle
\exp[-V_{\rm int}(q)/(k_BT)]
\sqrt{k_BT\,a(q)/(2\pi)}\right\rangle_{\Omega,O}.
\]

The average is over **normalized** uniform direction and Haar rotation
measures. It includes neither an extra rotational partition function nor a
second multiplicity for reaction sites already represented by facets. The
interaction energy has the same separated-fragment zero for every surface.
SI evaluation gives m³ molecule⁻¹ s⁻¹; the API reports cm³ molecule⁻¹ s⁻¹.
For zero potential and COM pivots this is exactly `πd² <v_relative>`.

A globally rotationally invariant PES allows fragment A to be fixed, leaving
five sampled variables: two for `n`, three for the relative Haar rotation.
Off-center pivot rotational contributions are retained even though the global
orientation has been removed. The CLI checks global rotation/translation
invariance before integration. A Cartesian harmonic expansion about one fixed
geometry fails this check and cannot serve as a capture PES.

For multiple facets, the reactant region is the exterior of the union of their
pivot balls. Only exposed boundary patches contribute: a configuration on
facet `j` is retained if every other pivot distance is outside its ball. Fluxes
of these patches are summed within each replicate. Duplicate facets are
rejected; internal facets give zero. This avoids counting overlapping reaction
regions more than once. General surfaces not expressible as this union require
a separate geometry/Jacobian implementation.

## Accuracy and efficiency

- Independent scrambled Sobol replicates sample the five angular variables.
  The reported standard error is the standard deviation of replicate integrals
  divided by the square root of the replicate count; it is an empirical sampling
  estimate, not a rigorous error bound.
- A result passes its numerical criterion only when twice that standard error
  and the change from the half-sized Sobol prefix both satisfy
  `absolute_tolerance_cm3_s + relative_tolerance*abs(rate)` at every temperature.
  Zero observed flux remains unresolved. `max_power` bounds the work; failure
  remains visible as `converged=False`.
- Boltzmann accumulation uses log sums. No arbitrary energy cutoff or clipped
  Boltzmann weights discard attractive configurations.
- Temperature-independent energies and mass metrics are cached in memory and,
  optionally, compressed NumPy files. Doubling evaluates only the new prefix.
  Cache keys include the potential identity, fragment masses/geometries, full
  surface definition, scramble seed and implementation version. A cache
  directory has one writer. Changing the energy zero invalidates its identity.
- Cartesian energy evaluations are batched. `workers>1` enables parallel batch
  evaluation only with an explicitly thread-safe evaluator. ZAFF defaults to
  its resident CPU energy-only batch owner; no gradient or Hessian is requested
  for flux sampling. Its force adapter requests only analytic energy/gradient.
- The selected surface receives a fresh independent estimate, rather than the
  minimum of noisy pilot values. Every competitive pilot must converge. A surface can be screened only
  when its empirical interval (twice its standard error plus the prefix change)
  lies above the best upper interval at every temperature; the report retains
  these screened indices and the rule. These statistical intervals are not
  rigorous bounds. `production_settings` can impose tighter accuracy on the
  independent final estimate. Production evaluates only the temperatures assigned
  to that surface; a cold, irrelevant temperature cannot force additional work
  on a surface selected solely at a higher temperature. A first/last candidate optimum is flagged; the CLI
  exits with code 2 for a boundary optimum or unresolved numerical convergence.
  Candidate surfaces are ordered along the declared search interval. This is
  a finite-grid variational result, not proof of a global minimum over all
  possible pivot positions.

Narrow attractive angular regions need sufficient samples: exploration and
surface refinement should test whether they are being resolved. Numerical
quadrature convergence does not certify the electronic surface or the fit.
An interaction-energy uncertainty `δV` produces a Boltzmann change up to
`exp(±δV/kBT)` where that bound holds, independently of quadrature precision.

## ZAFF and long range

`ZaffInteraction.from_artifact` loads the existing ARCHITECT portable artifact.
Provide `separated_energy_hartree` and `energy_zero_provenance`; the subtraction
is applied once. The fragment atom ordering must match the artifact. The
potential identity hashes the artifact and energy-zero declaration.

Use Gaussian charges and the qualified nonbonded model already in ZAFF. There
is no automatic switch to D3/D4 or another dispersion model. Exp-PE has its
original exponential tail, which must be assessed over the capture region;
it does not mathematically become `-C6/R6`. The CLI records an explicit
`long_range_description`. The existing capture residual fit preserves its
prior asymptotes; it cannot create a missing inverse-power tail merely by
adding exponentially decaying corrections. A potential choice or refit must
therefore be qualified against independent interaction energies, orientations
and the range containing the variational bottleneck before physical rates are
claimed. The rigid-water report below qualifies one existing solvent recipe against its source model; other interactions require their own molecular qualification.

## Default command input

```json
{
  "schema": "matrix.vrc.request.v1",
  "coordinate_file": "complex.xyzin",
  "zaff_artifact": "complex.zaff.json",
  "masses_amu": [1.007825, 15.994915],
  "radii_angstrom": [3.0, 4.0, 5.0, 6.0],
  "temperatures_kelvin": [200.0, 300.0, 500.0, 1000.0],
  "separated_energy_hartree": 0.0,
  "energy_zero_provenance": "replace with the actual same-field fragment reference",
  "rotationally_invariant": true,
  "long_range_description": "replace with the qualified interaction model and range",
  "cache_directory": "vrc_cache",
  "quadrature": {
    "seed": 104, "min_power": 8, "max_power": 16,
    "replicates": 8, "relative_tolerance": 0.01
  }
}
```

This illustrates the schema, not a molecular benchmark. Replace the masses,
energy zero and potential descriptions with the actual archived data. Masses
follow the original atom order and permit isotope-specific rates. The enriched
coordinate file contains the frozen ORACLE and SMITH records. Paths are relative
to the request file. No pivot, attachment atom number or new frame is specified.

The automatic route refines attachment-site pivots by default. Molecular
symmetry determines the allowed displacements and relates equivalent sites,
including atomic sites and nonplanar fragments. The radial grid seeds an
adaptive search without fixed displacement limits. A canonical request may
supply numerical search settings in the optional `pivot_refinement` object.
The report retains the initial-site and refined fluxes with paired uncertainty.
For energy- and angular-momentum-resolved flux, the initial and refined
surface candidates enter the same minimum selection at each `(E, J)`.
Qualified interactions screen the proposed surfaces for physical support.

ORACLE also proposes directional starting positions for lone pairs and
unpaired-electron sites of admitted atomic contacts. Bond directions and
main-group valence supply lone-pair candidates. The enriched population
section supplies atomwise spin where present, and an explicitly open-shell
fragment with a local valence deficit supplies a fallback radical center.
These initial displacements are geometric estimates. BANE-B refines the
radius and positions on the potential, pairs directions related by stored
symmetry, and keeps ring sites, atomic starting surfaces, and the original
contact labels. An isolated atom has no internal orientation and retains
its center-of-mass pivot.

For relaxed capture, `cache_directory` also stores pose batches with the
energy, both mass metrics, and both locked inertia tensors. The cache
depends on the potential identity, fragment geometries, masses, internal
subspaces, and the sampled relative pose. It is shared between the
energy-only and induced-metric treatments and across energy and angular
momentum grids. Surface normals are applied after retrieving the pose.
Resolved results report `relaxed_pose_evaluations` separately from the
number of poses entering integration.

### Planar boundaries, statistical weights and dynamics

An explicit surface may contain spherical and planar facets in the same
candidate. A plane is specified with `kind: "plane"`, the two
`pivot_*_angstrom` vectors, `normal_body`, `normal_fragment` (`"a"` or
`"b"`), `offset_angstrom`, and `window_radius_angstrom`. A spherical
facet uses `radius_angstrom` as before. The plane normal follows its
fragment. The kinetic factor includes the torque from rotation of that
normal. The plane window controls quadrature coverage. Increase it to cover
the full retained patch, or clip it with a sphere using
`surface_region: "intersection"`. The default `"union"` retains the outer
boundary of the combined interiors. Analytic separated-limit quadrature uses
spherical unions.

The optional `capture_normalization` object supplies `fragment_a_levels`,
`fragment_b_levels` and `entrance_levels` as lists of `[energy_cm, weight]`
pairs, `fragment_symmetry_numbers` as two positive integers and
`surface_symmetry_number` as one positive integer. State excitations use a
common ground-state threshold for the entrance measure. Count each
statistical multiplicity once, independently of explicitly sampled symmetry
copies. Canonical rates include the ratio of the electronic partition sums
and the rotational symmetry factors. Energy-resolved counts add the shifted
entrance-state counts before choosing the variational surface. The reactant
electronic and rotational factors are applied when forming the thermal rate.
For distinct, uncoupled electronic potentials, run each variational surface
family with its own entrance thresholds and symmetry, then use
`combine_electronic_capture_sectors` on the aligned results. The shared
reactant partition enters the combined thermal rate once.

For canonical rigid fragments, add `dynamic_recrossing` with controls such
as `pairs`, `steps`, `time_step_fs` and `plateau_tolerance`. Trajectories
start on the independently selected surface with flux-weighted
configurations and Maxwell momenta conditioned on crossing. Reversing each
momentum gives the paired contribution to the [flux-side correlation
function](https://doi.org/10.1063/1.436049). The output records the time
series, paired standard errors, energy drift and two-window plateau test.
The terminal plateau must be stable and agree within the specified
uncertainty with an earlier window ending at half the trajectory duration.
A corrected capture coefficient is reported when both windows agree. For chemical domains the signed channel contributions sum to the
total. They describe capture into the declared interior, with product
formation treated by the downstream kinetics. Repeat with a smaller step,
longer trajectory duration and independent launch samples for production
use.

For resolved spherical ORACLE–SMITH contact families, use
`"domain_interfaces": {}` to compute interchannel exchange on the finite
surfaces selected at each `(E,J)`. The nearest-contact equalities give
plane disks for equal radii and spherical caps for unequal radii.
The report checks exterior flux closure for each replicate and cell,
and keeps internal one-way exchange separate. The default radial support
starts at the smallest supplied contact radius. Qualified capture also
checks the coverage of its active local corrections.

The Python trajectory API can record an intermediate visit and a
persistent terminal outcome through a Cartesian fate classifier. It can
also release the rigid constraints after the same launch using Cartesian
velocity Verlet. With `propagation="flexible"`, supply
`internal_hessians_hartree_bohr2` as two isolated Cartesian Hessians in
fragment order to sample classical harmonic internal displacements and
flux-conditioned Cartesian momenta. External pose weights remain rigid.
This diagnostic reports trajectory outcomes without converting its
transmission into an absolute flexible rate.

[Compatibility audit against VaReCoF, POLYRATE and other VRC workflows](vrc_compatibility.md).


## Python use

```python
from pathlib import Path
from matrix_chem import read_molecular_symmetry, read_oracle_sonic_contract
from matrix_smith import read_gic_definition_from_xyzin
from matrix_kinetics import (compile_oracle_smith_surfaces, ZaffInteraction,
                            check_rigid_motion_invariance)

source = Path("complex.xyzin")
binding = compile_oracle_smith_surfaces(
    read_oracle_sonic_contract(source), read_gic_definition_from_xyzin(source),
    isotope_masses_amu, radii_angstrom,
    symmetry_operations=read_molecular_symmetry(source).operations)
potential = ZaffInteraction.from_artifact(
    "complex.zaff.json", separated_energy_hartree=E_A_plus_E_B,
    energy_zero_provenance="same field, declared separated fragments")
check_rigid_motion_invariance(potential, probe_geometries_original_atom_order)
report = binding.search(potential, [200., 300., 500., 1000.],
    potential_id=potential.potential_id, rotationally_invariant=True,
    engine_settings={"cache_directory": "vrc_cache", "batch_size": 256},
    seed=104, min_power=8, max_power=16, replicates=8, relative_tolerance=.01)
```

The CLI performs the rigid-motion check automatically. Pivots in the lower-level
`CanonicalVRC` reference API are an implementation detail; production users
provide ORACLE/SMITH records through the automatic binding.

## Verification

`tests/test_vrc_tst.py` covers the textbook free collision rate and unit
conversion, constant-energy Boltzmann factor, independent anisotropic Haar
integral `sinh(α)/α`, finite-difference validation of off-center-pivot mass
metrics, exposed-facet counting, cache restart/prefix reuse, independent
production after variational selection, existing GA/MC restart, real MIFUNE
trajectory restart, ZAFF analytic-force units, ARCHITECT residual fitting with
excluded data, CLI boundary status, automatic ORACLE attachment and structural-site
compilation, retained mixed ESALC evaluation, isotope/atom-order mapping, stale
frame rejection and completeness of nonlinear relative-pose coordinates.
These are numerical and integration
checks. The first molecular numerical benchmark is the rigid-water entrance
flux in [the water benchmark report](reports/vrc_tst_water_20261105/README.md).
It compares the original DEGAUSS O–O double exponential with its existing
Exp-PE translation using unchanged Gaussian charges; it is distinct from a
benchmark of the transferable ZAFF0 library or a prediction of stabilized
water-dimer formation.

## References

- Georgievskii, Y.; Klippenstein, S. J. Variable Reaction Coordinate Transition
  State Theory: Analytic Results and Application to the C₂H₃ + H → C₂H₄ Reaction.
  *J. Chem. Phys.* **118**, 5442–5455 (2003).
  [DOI: 10.1063/1.1539035](https://doi.org/10.1063/1.1539035).
- Georgievskii, Y.; Klippenstein, S. J. Transition State Theory for Multichannel
  Addition Reactions: Multifaceted Dividing Surfaces. *J. Phys. Chem. A* **107**,
  9776–9781 (2003). [DOI: 10.1021/jp034564b](https://doi.org/10.1021/jp034564b).
- Klippenstein, S. J.; Georgievskii, Y.; Harding, L. B. Predictive Theory for the
  Combination Kinetics of Two Alkyl Radicals. *Phys. Chem. Chem. Phys.* **8**,
  1133–1147 (2006). [DOI: 10.1039/B515914H](https://doi.org/10.1039/B515914H).
- Yang, L.; Sun, L.; Deng, W.-Q. van der Waals Function for Molecular Mechanics.
  *J. Phys. Chem. A* **124**, 2102–2107 (2020).
  [DOI: 10.1021/acs.jpca.9b11222](https://doi.org/10.1021/acs.jpca.9b11222).


## Energy resolution and quantum effects: reuse existing owners

The canonical rigid-fragment command above remains the executable VRC entry
point. It does not automatically produce channel Hamiltonians or quantum rates.
The general extension uses the following existing kinetic implementations;
no second scattering, tunneling, rotor or master-equation solver is needed.

| Required operation | Existing implementation |
|---|---|
| Variational state counts at supplied energy and fixed J | `master_equation.capture.variational_channel_crp` |
| General supplied microcanonical surface minimum | `master_equation.capture.minimize_supplied_microcanonical_flux` |
| Quantum transmission, including tunneling and reflection | `coupled_channels.coupled_block_transmission` |
| Grid, domain, energy and nested-channel convergence | `coupled_workflow.qualify_coupled_surface` |
| Curved-path semiclassical transmission | `tunneling_workflow.run_advanced_tunneling_workflow` (SCT route) |
| Thermal integration with a declared reactant partition | `advanced_tunneling.rates_from_cumulative_probability` |
| Common-model quantum/classical factorization, when explicitly justified | `variational_tunnelling.factorized_vtst_tunnelling` |
| Stabilization and competing reactions | Existing `master_equation` workflow |

Channel thresholds must include the centrifugal and angular-state contributions
at the same conserved J. Apply the existing variational channel count separately
for each J, retaining state multiplicities once. Angular quadrature weights are
not quantum degeneracies. The scattering owner consumes an actual Hermitian
channel operator, not just its local eigenvalues; transported bases and variable
kinetic coefficients belong in its block hopping matrices. Its transmission
includes below-barrier tunneling and above-barrier reflection and checks flux
conservation.

The thermal integration owner reports first-order rates for its supplied
reactant partition. Bimolecular use requires the matching relative-volume
normalization; relabeling an s⁻¹ result as cm³ molecule⁻¹ s⁻¹ is incorrect.
Finite energy windows, asymptotic channels and excluded tails remain explicit.

For barrierless capture there is no invented saddle frequency and no automatic
Wigner factor. Outer capture and an inner barrier must share the channel model,
energy origin and statistical normalization, or be connected through an explicit
intermediate in the existing master equation. Independent correction factors
cannot be multiplied without that physical specification. `VRCChannelSurface` now projects the existing interaction into a supplied
orthonormal angular basis. `run_vrc_quantum_channels` connects that operator to
these existing solvers and qualification controls; it does not construct a new
kinetic metric or angular-state catalog. The connection is independently tested
on the analytic and coupled-channel models described below.


## Connected quantum-channel API

`VRCChannelSurface` consumes the existing ORACLE/SMITH binding and a LINK geometry
map with shape `(radial_points, angular_points, atoms, 3)`, in fragment order.
It restores the PES atom order through that binding. Its contraction is

`H_ij(x) = T_transverse_ij(x) + sum_a w_a B_ai* V(x,a) B_aj`.

`B† W B = I` is mandatory; nonorthogonal input is rejected. Angular quadrature
weights are physical integration weights, while channel degeneracies belong to
the disjoint `VRCQuantumSector` records. Fixed-basis matrix projection never
diagonalizes at successive radii and discards the associated derivative terms.
For a moving basis or variable metric, wrap the projected surface with the
existing `CovariantChannelSurface`, including its connection and scalar terms.
All primitive/ESALC geometric and kinetic transformations remain with their
existing owners. The flat-measure kinetic convention must be supplied explicitly.

For a constant radial kinetic coefficient, the call is:

```python
from matrix_kinetics import VRCQuantumSector, run_vrc_quantum_channels

# projected_surface is a VRCChannelSurface built from the existing molecular
# binding, geometry map, PES, angular basis and complete transverse operator.
sector = VRCQuantumSector("J0-symmetry-sector", 0., 1., projected_surface,
                          kinetic_coefficient_cm=radial_coefficient)
result = run_vrc_quantum_channels(
    [sector], energies_cm=energy_grid, temperatures_K=temperatures,
    log_reactant_partition=log_Q_relative_and_fragments_at_V,
    reactant_reference_volume_cm3=reference_volume,
    energy_zero_id=projected_surface.energy_zero_id,
    qualification={"domain": radial_domain, "spatial_steps": [0.04, 0.02],
                   "domain_expansion": 2., "relative_tolerance": 0.002})
```

Coordinate units must match `radial_coefficient`. For a covariant surface its
owner supplies that coefficient, so omit it from the sector. Declared physical
asymptotic matrices are used by the existing lead-matching solver. The wrapper
checks common coordinate/PES/energy identities, sums sector probabilities with
the declared multiplicities, integrates once, and converts the first-order flux
with the explicit reference volume. Changing `V` and `Q_R` by the same factor
leaves the bimolecular result invariant. It never multiplies a separately
computed canonical capture rate by this result.

The result retains domain/grid/energy/basis controls and high-energy unitarity
bounds. Passing these controls establishes convergence of the supplied finite
operator, not angular/J completeness or molecular accuracy.

### Independent validation

Run `benchmarks/vrc_tst/qualify_quantum_channels.py` on Oracle or Mac Studio.
[Results](reports/vrc_quantum_20261105/README.md) compare transmission and thermal
integration against the exact symmetric Eckart solution and a two-channel
continuum ODE solution. No electronic data are fitted to these results.


## Radial reference and ZAFF geometry relaxation

ARCHITECT's `crisci_reference_radii` implements the five published normalized
radial nodes `X = (0, .2, .4, .6, 1)`, with `Rmin = 1.7 sum(r_cov)` and
`Rmax = 2 sum(r_vdW)`. Radii come from the existing chemical records. This
selector is distinct from the existing inverse-power-uniform selector and
launches no electronic jobs. See Crisci et al., JCTC 20, 9435–9445 (2024),
[DOI: 10.1021/acs.jctc.4c01076](https://doi.org/10.1021/acs.jctc.4c01076).

Let `q = (R, orientation)` denote fixed soft coordinates, `V_D(q)` the rigid
DFT interaction, and `u_D(R)` its value along the declared reference path.
Let `u_H_rel(R)` be the relaxed high-level radial reference. ZAFF supplies
`d_Z(q)` by minimizing the remaining internal coordinates at fixed `q`,
subtracting the isolated-fragment relaxation energies once. The composed energy is

`U(q) = V_D(q) + u_H_rel(R) - u_D(R) + d_Z(q) - d_Z(q_ref(R))`.

The final subtraction prevents double counting relaxation already present in
the high-level radial reference. On the reference path the energy equals
`u_H_rel` exactly. All components must use the same radial coordinate, atom
order and separated-fragment zero. `reference_corrected_vrc_energies` assembles
these arrays and requires both relaxation arrays together. It is an energy
assembly function, not a constrained optimizer or a derivative evaluator.

The DVR owner `harmonic_transverse_relaxation` provides the harmonic
response `delta_s = -K_ss^-1 f_s` and `delta_E = -.5 f_s^T K_ss^-1 f_s`.
For pose-by-pose capture, set `fragment_relaxation` to `rigid` (default),
`energy-only`, or `induced` on an automatic request with a complete native
ZAFF potential. The latter two minimize internal Eckart displacements at
every sampled relative pose. The active subspaces and energy zero must
describe the same isolated fragment minima used in the reactant partition.
Linear fragments relax along longitudinal stretches to retain the same
rotor degrees of freedom.

On the relaxed section, implicit differentiation of the stationary
conditions gives `ds/dq = -K_ss^-1 K_sq`. Rotation of the internal basis
contributes to `K_sq` through the Cartesian gradient. The mass metric
`g = (dx_rel/dq)^T M (dx_rel/dq)` changes both the normal velocity and
the phase-space measure, whose factors relative to the rigid Haar measure
are `sqrt(n^T g^-1 n)` and `sqrt(det(g)/det(g_rigid))`. Here `n` is the
dividing-surface covector in the pose coordinates. At fixed total angular
momentum the locked inertia also comes from the relaxed metric. The
energy-only control uses the same optimized energies with the rigid
kinetic measure. This is a classical restriction to the relaxed section.
Transverse vibrational free energies and nonadiabatic couplings are
outside this calculation.

### Angular dividing-surface shapes at fixed energy and angular momentum

Set `angular_shape_amplitudes` to positive trial coefficients on a resolved
automatic or qualified request. The search adds the positive and negative
values along each symmetry-allowed quadrupolar direction to the spherical
family. The local radius is `d * exp(n^T (A + O_B B O_B^T) n)` in the
frame of fragment A, with traceless symmetric tensors in the two body
frames. The stored symmetry operations relate fragment tensors, and the
physical rotation rank controls whether a fragment contributes all
quadrupolar directions, only its axial direction, or none. The area
weight uses the local radius and the normal covector includes angular
and rotational derivatives. Each candidate is a complete exposed union
and preserves the parent contact and approach labels. The existing
variational integrator selects the minimum at each `(E, J)` on pilot
samples and evaluates the selected cells independently. This is a
finite variational search over shape candidates.

The molecular benchmark uses the [published NH3 + Br potential](https://doi.org/10.5281/zenodo.23302402)
for both comparisons. It compares all three relaxation modes on one fixed
dividing surface and tests angular shapes separately against the spherical
family on the rigid reference. At 298 K the energy correction changes
the canonical flux by +0.90%, and the induced metric adds +0.28%.
The finer resolved integration gives a 0.159% reduction after angular
shape selection. The OH + methanol check preserves the sum over the
automatically assigned CH and OH approach channels in every replicate
of its 16 selected energy and angular-momentum cells.
[NH3 + Br results](papers/vrc_tst/data/nh3_br/relaxed_shaped_capture.json).
[OH + methanol results](papers/vrc_tst/data/acquired_reaction_domains/shaped_flux_check.json).

The second molecular check, [OH + methanol](reports/vrc_oh_methanol_20261105/README.md),
uses two automatically generated exposed contact facets and the existing
published full-dimensional PES. Independent angular integration agrees with
randomized production within 0.091%. `test_vrc_radial_reference.py` checks the
published radial nodes, the common energy zero, off-reference anisotropy and
relaxation double-count prevention. The final combined remote suite passes 92 tests.


## Calibrated MC-PDFT data for a ZAFF surface

The electronic model in Crisci and Barone, JCTC 20, 8539–8548 (2024),
[DOI: 10.1021/acs.jctc.4c00911](https://doi.org/10.1021/acs.jctc.4c00911),
is multiconfiguration pair-density functional theory (MC-PDFT), distinct from
Monte Carlo nuclear sampling. It calibrates the hybrid contribution along an
accurate radial path. PySCF documents this model at
https://pyscf.org/user/mcpdft.html; its MC-PDFT module is installed on the verified
Mac Studio runtime.

For the proposed fitted route, acquire a finite, authorized MC-PDFT set,
then use ARCHITECT's existing residual PES fitter. Preserve the active space,
electronic state, exact hybrid convention, fragment reference, calibrated
radial parameter and its derivatives with the data. Withheld angular
configurations check the multidimensional fit independently of the radial
calibration. Dense GA/MC/MD and flux sampling then use the analytic ZAFF field.
This route has been defined, not yet run as a molecular MC-PDFT/ZAFF fit.

If the mixing parameter is geometry dependent, `E(x,a(x))` requires

`g = E_x + E_a a_x`

`H = E_xx + E_xa a_x^T + a_x E_ax + E_aa a_x a_x^T + E_a a_xx`.

The generic backend helper
`matrix_pyscf.parameter_response.geometry_dependent_parameter_jet` implements
this chain rule, including nonlinear dependence on the parameter. It consumes
backend partial derivatives and the existing SMITH geometric derivatives; it
does not implement a new electronic solver, calibrator, state tracker, or job
launcher. Three remote tests compare with an independently differentiated
composed polynomial and check constant-parameter reduction and input symmetry.
Do not feed fixed-parameter gradients into the PES fit as total gradients.

For OH + methanol, the resolved calculation uses the original unsummed
rotational levels and preserves their physical J labels. Its capture kernel
conditions on total mechanical angular momentum rather than relabeling an
orbital partial wave. The complete example connects both product channels to
the existing E,J master equation and includes a separate angular-transfer
sensitivity calculation. No J-summed curve is inverted or arbitrarily split.
See `reports/vrc_completion_20261106/README.md`.


## Energy and total-angular-momentum calculation

`matrix_kinetics.vrc_resolved` exposes `resolved_surface_flux`,
`variational_resolved_flux`, `thermal_resolved_rate`, and
`thermal_resolved_statistics`. Surface selection takes place before energy
and J summation, with an independent production stream. Total angular momentum
is conditioned with `B = I_A + I_B + mu(R² 1 - RRᵀ)`. Semiclassical shells
`[hbar J, hbar(J+1)]` include their angular-vector measure; do not multiply
by another magnetic factor. Discrete internal spectra are convolved separately.
The exact separated-reactant limit is available with
`include_separated_asymptote=True`; it requires a declared zero asymptotic
interaction and evaluates no source energies. Atom-atom capture continues
through the existing orbital capture owner.

The command accepts `flux_mode="energy-total-J"`, `energy_cm`, `j`,
`energy_reference`, and `resolved_quadrature`. The result retains counts,
cell errors, selected surfaces and thermal rates. Thermal uncertainties sum
all correlated E,J cells **inside each independent production replicate**
before estimating the standard error. Upper-J weights, finite-boundary weights
and energy/J/domain refinements remain separate checks. A failed numerical
criterion produces exit code 2 and is never labeled converged.

Portable charge-free interfragment components use
`potential_kind="interfragment-inverse-power"` and
`matrix.zaff.interfragment-inverse-power.v1`. Their content hash includes the
coefficients, pair groups, radial powers and provenance. The existing native
ZAFF artifact route remains the default and supplies complete intra- plus
interfragment fields when flexible dynamics or constrained relaxation is used.

For a single capture well with collisions preserving J, setting
`execution.independent_angular_blocks=true` invokes the exact block reduction
in `master_equation.angular_blocks`. Each block uses the existing solver;
absolute capture weights recombine the partial rates. Any angular-transfer
term rejects this reduction and requires the full E,J operator. The latter
constructs equal-energy angular pairs in vectorized blocks without a Gaussian
range cutoff or a dense global matrix.

The molecular demonstration is a source-surface representation and kinetic
coupling test. Its fitted entrance interaction is not an MC-PDFT-calibrated
molecular surface. The electronic calibration and nonlinear relaxation
routes described above use their own surface data and common energy origins.
