# SATI: certified trial directions and planar AS references

KeyMaker `sati-coupled-thermal-vibronic.v12` calls the standard SATI owner
`matrix_trinity.thermal_tensor_response.run_tensor_thermal_workflow`.
The Python namespace is historical; SATI owns the vibronic calculation.
Previous KeyMaker versions remain available.

## Numerical representation

The physical Hamiltonian keeps every supplied signed potential, kinetic,
electronic and optical contribution. Quadratic operator-error certificates
include the exterior ladder term in `P q² P` and `P p² P`. The norm of
`P q P` squared is insufficient for this purpose. Complementary spectral
and collective-square bounds permit controlled compression without deleting
individual input coefficients.

The projector algorithm can build its trial directions with a second,
independently certified compact operator. Its operator error, multiplied by
the packet norm, plus the vector-action error must fit the existing direction
budget `epsilon / (phase_per_cm_fs * dt)`. All local time exponentials still
use the original, tightly qualified Hamiltonian. This controls the direction
construction, not the complete time-dependent projector error. Time-step,
tensor-rank, local modal-space and spectral convergence remain independent
requirements. Packets are never renormalized.

Repeated local contractions use a cached path. Two-site environment packing
may use one eighth of the declared workspace, rather than a fixed 192-MiB
cap. This is a contraction change only. Operator and algorithm identities bind
time checkpoints; earlier files and running reference calculations are kept.

Sparse environment and two-site contractions retain every nonzero MPO entry,
including arbitrarily small coefficients. A matrix-density test chooses
between sparse and dense contractions; it is not a coefficient threshold.
Complex contraction tests compare these paths directly with the full tensor
expressions, in addition to the complete dense-Hamiltonian response checks.

The common `qualify_thermal_correlation_profile` helper applies the same
Fourier-grid, window, supplied norm-drift and Gaussian-tail tests to analytic
and tensor correlations. It cannot certify modal-space convergence.

## Adiabatic shift

`prepare_common_quadratic_operators(..., pes_model='AS')` retains the supplied
final minimum positions in the common ESALC chart and uses the initial force
constants and Wilson metric. `adiabatic_shift_states` identifies the states
with minimum data; any explicitly excluded auxiliary state retains its
declared expansion. The same selection is available through
`prepare_local_coupled_fields`. For the pyridine comparison, nπ* and ππ* use
their planar minima and the auxiliary A₂ state retains its VH reference.
The common-reference electronic origins remain fixed by the local-field owner.

The existing harmonic and single-counted DVR contractions then generate AS
and AS+DVR. A promoted coordinate is replaced once, not added to a complete
harmonic calculation. Finite DVR acquisition, fits and the common electronic
gauge remain unchanged. The source geometries, curvatures, properties and
qualified phase records must be identified explicitly.

`independent_quadratic_harmonic_models` converts stable, uncoupled complete
quadratic coefficient fields into the existing analytic Gaussian FC/HT thermal
model. It retains residual forces and both metrics, rejects electronic
coupling and explicit DVR terms, and has no oscillator occupation cutoff.

## Verification

Oracle numerical evidence is saved in
`docs/research/mr_pbe/pyridine_AH_VH_HT_DVR_300K_20261227/certified_trial_AS_20261228/`.
Checks include independent dense physical Boltzmann traces, complete coupled
HT/DVR Hamiltonians, exact two-site propagation and reversal, nonlocal
interactions, restart reuse, exterior-ladder error bounds, minimum-displacement
AS reconstruction, and all six coupled/split KeyMaker v9/v11/v12 routes.
The initial catalog check detected an index that included a draft protocol;
the corrected frozen index excludes drafts and all six route checks pass.

These are code and finite-model qualifications. The molecular VG/AS/VH/AH
spectra require their own completed convergence records before final export.
