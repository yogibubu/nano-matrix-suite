# Coupled thermal vibronic spectra

KeyMaker protocol: `sati-coupled-thermal-vibronic.v1`.
Scientific owner: `matrix_trinity.coupled_thermal_workflow` (TRINITY/SATI).

```sh
matrix-keymaker --coupled-thermal-vibronic request.json --coupled-thermal-output result.json
```

The qualified versioned Oracle installation exposes the same options through
`/home/enzo/matrix/bin/matrix-keymaker-vibronic`; the scientific code remains
in the TRINITY package of that release.

The request schema is `matrix.trinity.coupled_thermal_request.v1`. The executable
example in `tests/test_coupled_thermal_workflow.py` supplies all required fields.
It is a synthetic qualification example, not an indole or pyridine input.

## Scientific inputs

Supply one identified geometry, isotope/coordinate basis, ordered electronic
labels, source SHA256 values and a qualified joint optical/NAC gauge. These
are upstream evidence, not state identities inferred by the thermal solver.
The nuclear map has Cartesian rows in bohr and dimensionless reference-mode
columns. SMITH and TRINITY own its derivation from internal coordinates.

Positive initial frequencies, diagonal electronic origins, tuning gradients
and the initial residual gradient use cm^-1. FC dipoles use atomic units.
Response vectors use hartree/bohr; alternatively a completed native Gaussian
response log, its hash and native response controls can be supplied. The
native vector must already share the declared atom order, frame and gauge.
A mismatch is rejected; the adapter does not invent an alignment or phase.

`reference_nac_lvc` divides by the CAS gap and multiplies by the MC gap.
Both gaps are derived from the supplied energies of the ordered states.
Every supplied coupling enters both Hermitian matrix elements, with its sign.
`thermofield_parameters` retains the initial residual force and produces
the physical/auxiliary oscillator pair at the requested temperature.

## Numerical controls

Supply a spectral axis, Gaussian standard deviation, positive integer weights
for all doubled oscillators, increasing occupation budgets, explicit memory and
state limits, and Krylov checkpoint/maximum-step controls. No limit is increased
automatically. `gaussian_lanczos_profile` owns the stationary spectral solve.
Quadrature checks and the change between occupation budgets are reported
separately. One budget can run, but cannot certify basis convergence.

The output is dipole-strength density per cm^-1. The photon-energy absorption
factor is explicitly not applied. Temperature, source norm, source fingerprints,
coupling conversion, basis sizes and checks accompany the profile.

This protocol reproduces the harmonic FC LVC/thermofield model used for the
coupled pyridine and indole controls. It does not silently combine adiabatic HT
derivatives or DVR potentials with that model. General prepared coupled nuclear
and optical operators retain their separate TRINITY/DVR owners and finite-model
thermal assembly in `solution-anharmonic-ensemble-pmm.v1`. TI/TD harmonic FC/HT
spectra retain `sati-harmonic-vibronic.v1`; sparse analytic DVR fitting retains
`dvr-sparse-analytic-fit.v1`.

## Qualification

Tests compare the uncoupled result with an independent analytic thermal trace,
check signed CAS/MC gap conversion and joint electronic phase reversal, read a
completed native response, exercise the actual KeyMaker route, and reject
missing phases, wrong frames, unsupported operators, negative frequencies and
invalid budgets. Existing independent finite-matrix, NAC covariance and
coupled-ensemble regression tests accompany these integration checks.

Production runs on Oracle or Mac Studio. Installation can be versioned alongside
active campaigns; replacing a loaded environment is not required.

## Standard HT/DVR and acquisition routes

The extended spectral protocol is `sati-coupled-thermal-vibronic.v2`, owned
by `matrix_trinity.coupled_extended_workflow`. The same KeyMaker command
dispatches by the explicitly supplied request schema. The original v1
harmonic FC calculation remains available without changing its input.

Version 2 accepts FC or FC+HT source amplitudes. In an adiabatic optical
input it subtracts the response of the retained electronic states before
including their explicit coupling. FC and HT amplitudes interfere in the
same nuclear basis. A DVR operator must identify its common coefficient
basis and supply qualified kinetic, potential and optical matrices. The
promoted coordinate occurs once in an explicit disjoint DVR/SAM partition.
The initial shared-S0-path/frozen-SAM model is declared in the request;
this route does not infer unavailable mixed operators or repair imaginary
curvatures. The factorized initial model must be qualified by its producer
before it is used for a molecule.

The finite relaxed path is itself a standard KeyMaker calculation:

```sh
matrix-keymaker --relaxed-dvr-path acquisition.json \
  --dvr-path-output path_result.json --dvr-path-prepare-only
matrix-keymaker --relaxed-dvr-path acquisition.json \
  --dvr-path-output path_result.json
```

Its protocol is `sati-relaxed-dvr-path.v1`; the executable owner is
`matrix_trinity.relaxed_dvr_path_workflow`. Request schema:
`matrix.trinity.relaxed_dvr_path_request.v1`. The request identifies the
authorized compute host, ground-state force field, source of the imaginary
mode, approved finite acquisition plan, Gaussian route/basis/resources,
SCF checkpoint, optimizer settings and point order. Input artifacts carry
their content hashes. Prior coordinates, native forces, checkpoints and
consumed budgets are explicit optional restart inputs.

The preparation gate calls the standard SMITH mass-metric transport and
checks every active transverse LINK realization. Frozen SOOP covectors and
their offsets follow the same rigid transformation as an ORACLE import.
The production service checks the fixed amplitude at each realization and
reserves a budget entry before launching a new electronic evaluation.
Failed attempts remain counted. A reused point that misses the transverse
gradient threshold is continued with LINK within its remaining budget.

For a qualified molecular-plane reflection, the explicit request contains
`symmetry_reduction = {"operation": "molecular_plane_reflection",
"independent_branch": "nonnegative"}`. The standard DVR symmetry owner
checks reference geometry, isotope-preserving atom permutation and oddness
of the complete promoted covector. Only zero and positive amplitudes
require electronic acquisition. Negative geometries and scalar energies
are obtained by reflection. Vector and electronic operators require their
spatial transformation and declared electronic parities; they are not all
assumed even. Reconstructed points retain their symmetry provenance and
are not counted as independent fit-validation observations.

An optional explicit `vertical_stage` requests the existing LINK/Gaussian
energy-only adapter on those same independent relaxed geometries, including
the full requested state manifold and APOC tracking records. It has a
separate fixed electronic budget. Interpolation remains with
`dvr-sparse-analytic-fit.v1`; no dense DVR node launches a QM calculation.

Application files contain molecular data and requests. Coordinate,
constraint, symmetry, restart, budget, operator and thermal checks live in
the standard nano-MATRIX owners. The tests compare the finite coupled
DVR thermal trace with an independent Boltzmann sum, source amplitudes with
explicit finite matrices, phase covariance, frozen-coordinate transport and
restart/resource guards.

# Reporting a completed symmetric path

KeyMaker accepts `--relaxed-dvr-path REQUEST --dvr-path-output RESULT
--dvr-path-report-only`. This calls the existing path owner in read-only
electronic mode: it never submits a QM job. The request supplies `path_report`
with physical `state_labels`, matching `reference_state_ids`, `display_states`,
an `output_directory`, and an explicit `source_root_map` when checkpoint
fingerprints have been archived on another host. `authorized_host` still gates
the computation. The report follows the whole declared manifold with APOC AO
transition-density overlaps, includes ground-state relaxation in every total
potential, and measures each curve from its own planar value. Filled markers
denote independent calculations and open markers their reflected partners.
Connecting lines guide the eye only; this output never qualifies a DVR fit.

## Coupled electronic AH/VH models

Version `sati-coupled-thermal-vibronic.v3` uses the same KeyMaker command with
schema `matrix.trinity.coupled_thermal_request.v3`. SATI is the vibronic tool;
its retained Python package name `matrix_trinity` does not assign this
functionality to the vibrational spectroscopy tool TRINITY.

The reference implementation is SATI v0.1.0rc8, associated with *Effective
Harmonic and Anharmonic Models for Vibronic Spectra* (JCP26-AR-05200R;
acceptance reported by the author on 26 December 2026). Its FC/HT, TI/TD,
internal-coordinate, coupled nuclear DVR and common-mode anharmonic methods
are the starting point. The present extension explicitly couples electronic
states. The thermofield representation itself is established theory, not a
new result of this implementation. The source release is
https://github.com/yogibubu/SATI-standalone/releases/tag/v0.1.0rc8 .

Supply `quadratic_fields` containing `pes_model` (`AH` or `VH`), complete
`potential_cm` and `kinetic_cm` matrices for each electronic state, an explicit
`representation` (`adiabatic` or `diabatic`), the same `coordinate_basis_id`
and `geometry_id` as the optical/NAC packet, and a qualified joint transport.
Matrices are coefficients of q.q/2 and p.p/2 in the dimensionless initial
oscillator frame. The initial coefficients are both diag(omega). AH fields
retain the displaced expansion points and their forces; VH fields are
evaluated at the common initial geometry. Merely changing the model label or
replacing a list of frequencies does not construct either model.

For adiabatic input the explicit retained-state response is removed once:

    K_diab,i = K_ad,i - sum(j != i) 2 lambda_ij lambda_ij^T/(E_i-E_j).

The optical owner performs the matching subtraction from the adiabatic HT
derivatives. Electronic phases and the complete mixed curvature tensors must
be common to these two operations. Degenerate states require an explicitly
supplied nonsingular diabatic field rather than this local subtraction.

The initial harmonic density defines a canonical thermal purification.
Coordinates transform as q = sqrt(n+1) Q + sqrt(n) Q_aux; momenta transform
as p = sqrt(n+1) P - sqrt(n) P_aux, where
n = [exp(omega/(k_B T))-1]^-1. The initial residual force translates every
potential and optical operator. `quadratic_thermofield` retains the full
quadratic differences from the initial Hamiltonian, including q-q and p-p
mixing and the resulting constants. Products are evaluated before basis
projection: an intermediate ladder state outside the retained occupation
space cannot be discarded. No matrix coefficient is screened. Negative
remaining SAM curvatures cannot be repaired by taking their absolute value;
they require their qualified anharmonic operator or promotion to DVR.

With DVR, `sam_mixed_terms` supplies complete `potential_cm` matrices and
the real factors `momentum_imag_cm` of the imaginary DVR momenta. Two
antisymmetric real momentum factors yield a real Hermitian mixed kinetic
term. These terms act as tensor factors without constructing the expanded
Kronecker matrix. The constant produced by the initial-force translation of
the mixed coordinate terms is retained.

The inherited initial thermal model is explicitly the shared-S0-path,
frozen-SAM model. Its producer must supply the initial mixed coordinate and
momentum matrices, both zero for this declared factorization. Nonzero
initial mixed operators are rejected; they are not silently omitted. A
different initial thermal model requires its own qualified implementation.
This restriction does not authorize dropping final mixed operators.

Numerical qualification compares operator products with independent ladder
contractions, checks the adiabatic curvature by finite differences of the
coupled eigenvalues, recovers the established LVC limit, compares a thermal
quadratic HT spectrum with an explicit Boltzmann sum, checks mixed DVR
momentum factors against complete product matrices, and reverses the joint
electronic/optical gauge. Molecular spectrum qualification additionally
requires the actual operator transport, fit/domain/basis evidence and
converged spectral calculations. Unit tests alone do not qualify a molecular
spectrum.
