# Prescribed HDC occupation energies, nuclear frame, and statistics

## Energy contract

`HDCPolynomialEnergy` is the primary energy object. The implemented convention is

E(n) = E0 + sum nu_i n_i + sum Xii n_i(n_i-1) + sum(i<j) Xij n_i n_j
     + sum(i<=j<=k) Yijk product_r (n_r)_[multiplicity(r)] / product_r multiplicity(r)!.

Y is an optional symmetric third derivative in occupation space, not the cubic
potential derivative F3. Falling factorials ensure that Y does not alter the
0/1/2-quanta anchors. Arrays are copied and read-only. Energy coefficients are
not fitted to auxiliary Hamiltonian eigenvalues. `sam_hdc_polynomial_energy`
reuses the scalar HDC prescription at these anchors, including full virtual
polynomial actions before projection and G1/G2 kinetic terms. This is a declared
quadratic effective-X model; higher-excitation scalar pair sums need not equal
its polynomial extrapolation.

Both ESALC-C and ESALC-I feed `SAMVPT2Field.from_trinity` and then the same
polynomial/state/property API. ESALC-C uses Cartesian primitives; ESALC-I uses
internal-coordinate primitives. Metric derivatives, measure/pseudopotential,
coordinate gauge, and all field/property derivatives must accompany the chart.
A reduced force-field model must be defined once in its acquisition basis and
transported as a whole. Two independently truncated fields in different charts
are not generally the same Hamiltonian. The H2CO demonstration is rectilinear;
it is not a new molecular qualification of every curvilinear chart.

## Isospectral frame

The optional explicit production entry point `solve_sam_hdc_polynomial`
constructs normalized states while preserving every prescribed polynomial
energy. The historical `solve_sam_hdcpt2` normal-form API remains available;
its spectrum is different and must not be relabeled as the prescribed-X model.

Let D=diag(Epol-min(Epol)+s)>0, where s is the lowest positive harmonic frequency
of the connected component. V is the off-diagonal cubic-plus-quartic matrix.
Define B=D^-1/2 V D^-1/2 and

A=D^1/2 [I+B(I+B^2)^-1/2] D^1/2.

The sorted spectral frame T of A defines H_eff=T diag(sort(Epol)) T^dagger.
Auxiliary eigenvalues are discarded. This is an explicit, nonunique choice of
wavefunction continuation; prescribing energies cannot determine wavefunctions.
The analytic matrix function has no exact/near degeneracy partition. Isolated
auxiliary projectors vary continuously with continuous input operators and
energy coefficients. Unresolved auxiliary degeneracies carry only a subspace
meaning. Phase choices of individual columns are not observables.

Because f(B)=B+O(B^3), at fixed nonzero harmonic gaps the auxiliary operator is
H0 + lambda V3 + lambda^2[diag(E2)+V4_off] + O(lambda^3), up to a scalar shift.
When E2 is the VPT2 diagonal, the added cubic self-energy on the diagonal affects
nondegenerate eigenvectors first at third order. The first and second order
wavefunctions are therefore those of the original declared model. At resonance
the finite continuation is a model, not an exact molecular solution. Independent
components are solved separately and combined as a tensor product. X/Y cross
coefficients also contribute to the connectivity graph.

The previous exact-block two-stage construction is retained for reproducibility.
It has a demonstrated discontinuous raccord when cubic and diagonal quartic
operators coexist. It is not used to prove continuity of the new frame.
Separately, the scalar anchor routine inherits signed diabatic DC/HDC branch
conventions. Continuous frame construction does not make discontinuous input
coefficients continuous across a parameter path; branch transport/definition is
an independent requirement. No unconditional geometry-path continuity claim
is warranted by the fixed-field molecular example.

## Parallel quantum Wang-Landau

SENTINEL samples occupations by symmetric addition/removal/transfer moves, with
invalid moves as self-loops. Each parallel CPU/CUDA/MPS walker has its own bias,
histogram and random stream; normalize each DOS before averaging. When the first energy bin provably contains only the unique
zero-occupation ground state, its count and Boltzmann contribution are included
analytically; the excited DOS is normalized to the remaining exact count. This
prevents a stochastic estimate of Q_exc from dropping below one. The existing
1/t refinement avoids an indefinitely fixed modification factor. FP64 CPU and
FP32 device paths remain explicit. New Y evaluations use shared sparse unique
monomials in batches, without dense cubic contractions. Both compiled CPU and batched device paths use linear-cost X updates; the
compiled path periodically reanchors incremental energies. The exact zero-occupation
energy is set to zero before the boundary test so that roundoff cannot reject
the ground state. SENTINEL exposes a `cpu` extra for Numba; without it the
existing Torch path remains available through the `gpu` extra.

The physical domain consists of complete shells on which every quantum addition
has a strictly positive sufficient bound. For Y,

Delta_i E_Y = (1/2) sum_jk Y_ijk n_j(n_k-delta_jk).

For an initial total occupation at most N-1, its lower bound is
(1/2)(N-1)(N-2) min(0,min_jk Y_ijk). This extends the existing X-only monotonicity
certificate. Binary search finds the last certified shell. The test is
conservative and is not a dissociation-energy calculation. X and Y are not
changed to hide descending branches. DOS normalization is the exact count of
occupations in the retained shell domain, not proof of statistical convergence.

Recent parallel studies distinguish independent full-range walkers from
energy-domain decomposition, load balancing and replica exchange. The legacy
CPU/GPU API uses independent batched walkers. The separate production CPU
replica-exchange API is described below; no cross-program scaling claim is made. See Naguszewski, Woodgate and
Quigley, CPC 324, 110125 (2026), DOI 10.1016/j.cpc.2026.110125.

## Transition states and rotation

`transition_state_hdc_polynomial_energy` applies scalar HDC only to the retained
Z3 of a saddle QNF at fixed real reactive action I; eliminated self-energies are
already in Z4 and are not repeated. The unstable coordinate has no bound-state
occupation. `sample_transition_state_wang_landau` returns a conditional transverse
partition, with the scalar barrier included once. It supplies neither an action
integral nor a transmission probability or full rate.

`convolve_hdc_rotational_levels` accepts exact rotor energies and supplied M and
spin/statistical weights. Uniform DOS convolution uses linear energy deposition
and FFT, conserving state count and first moment. Canonical quantities use the
actual discrete rotor energies and sampled within-bin vibrational moments,
therefore log Qrv=log Qv+log Qr without a bin-center Boltzmann approximation.
No extra symmetry division is silently applied. This is the separable rotor
limit; channel-dependent rotational levels are required for explicit coupling.

## Hot spectra and cascades

A DOS is not an intensity model. Canonical hot spectra combine microcanonical
transition-strength averages with rho(E) exp(-beta E)/Q. Collisionless cascades
instead require energy-resolved Einstein rates, transition probabilities and an
energy-conserving cooling/master-equation step. A second, frozen-bias sampling
stage is the established route to conditional spectral averages (Mackie et al.,
JCP 149, 134302, 2018; TCA 140, 124, 2021). The generic HDC property interface
supplies amplitudes in finite state spaces. No production WL conditional-spectrum
accumulator, high-energy cascade calculation, or UV-excited PAH qualification is
claimed by this increment. The local polynomial's physical excitation window
must be checked before using it for any hot spectrum.

## Same-Hamiltonian qualification and targeted refinement

An isospectral, orthonormal frame does not alone establish accurate resonant
functions. `audit_hdc_wavefunctions(H, U, reference, operators=(O,))` uses an
identical physical basis, Hamiltonian and operator for unique overlap matching,
principal-subspace overlaps, physical residuals and amplitude/strength errors.
Prescribed HDC energy agreement is deliberately not an accuracy criterion.

`refine_hdc_wavefunctions(H, U, prescribed_cm, workers=2)` enlarges a collective
Rayleigh–Ritz space with orthogonalized physical residuals. Dense or matrix-action
Hamiltonians are accepted. Defaults: residual tolerance 1e-5 cm^-1, 32 iterations,
at most 512 subspace columns. Budget exhaustion returns `converged=False`; inspect
this flag before using the frame. Physical Ritz energies are diagnostic only:
`energies_cm` remains an unchanged copy of the HDC energy list. This is a
variational refinement of functions with prescribed HDC energies, not a unique
wavefunction consequence of X. Only requested columns are returned; full-space
closure cannot be claimed from a partial frame.

The harmonic operator must include complete ordered monomial action before
projection. Comparing different force-field or kinetic conventions is not a
same-Hamiltonian reference test. Finite-matrix residual convergence also does
not imply shell convergence or global confinement of a local quartic potential.

## Automatic branch and subspace transport

Initialize with `initialize_hdc_branches(e, U)`, then use
`transport_hdc_branches(previous, e_new, U_new, basis_overlap=S)`.
Supply the actual harmonic-basis overlap S when coordinate bases differ; omit
it only for a common physical basis. Unique overlap assignment follows branches;
ambiguous/degenerate branches form collective blocks, aligned by SVD/polar
transport. Existing blocks persist along the path. Insufficient principal
overlap raises an unresolved-step error, requiring a smaller step or larger
root pool. Thresholds are declared numerical controls independent of molecule.

The returned `energy_matrix_cm` retains every off-diagonal element generated by
block rotation. Its diagonal is not substituted for its eigenvalues or the X/Y
polynomial. Use `transport_hdc_operator(O, final, initial)` for scalar/vector/
tensor properties in the incoming eigenbases; endpoint rotations are applied
consistently. Scalar energy discontinuities cannot be repaired by a gauge
rotation; physical overlap and continuous input branches remain required.

## Compiled anchor evaluation

The HDC energy anchors use parallel compiled occupation sums. Ordered local
ladder factors are packed for occupations 0, 1 and 2. Contributions reaching the
same virtual target are summed before squaring, preserving interference. The
quartic diagonal is selected by even modal parity in O(m^2); all corresponding
ordered G2 terms are retained. This exact diagonal optimization does not remove
off-diagonal quartics from a subsequent wavefunction calculation. The anchor
count is 1+2m+m(m-1)/2, including the zero-, single-, overtone- and binary anchors.

## Production thermal convergence and replica-exchange sampling

Three production interfaces are available without molecule-specific controls:

```python
from matrix_trinity import (
    HDCPolynomialEnergy, converge_hdc_thermal_domain,
    sample_hdc_windowed_wang_landau,
)

# nu, X and optional Y use the prescribed effective-energy convention above.
model = HDCPolynomialEnergy(E0, nu, X, y_tensor_cm=Y)
canonical = converge_hdc_thermal_domain(
    model, temperatures_K=(100., 200., 300.), max_total_quanta=64,
    partition_tolerance=1e-4,
    mean_energy_tolerance_cm=.01,
    heat_capacity_tolerance_over_k=.001,
)
assert canonical['converged']

wl = sample_hdc_windowed_wang_landau(
    model, temperatures_K=(100., 200., 300.),
    max_total_quanta=canonical['canonical'].domain.physical_max_total_quanta,
    energy_bins=192, ladders=8,
    adaptation_steps=8_000_000, measurement_steps=20_000_000,
    partition_relative_standard_error=.005,
    observables={'total_quanta': lambda occupations: occupations.sum(axis=1)},
)
if not wl['converged']:
    # Continue the saved adaptive or frozen trajectory; do not silently restart.
    wl = sample_hdc_windowed_wang_landau(
        model, temperatures_K=(100., 200., 300.),
        max_total_quanta=canonical['canonical'].domain.physical_max_total_quanta,
        energy_bins=192, ladders=8, adaptation_steps=16_000_000,
        measurement_steps=40_000_000, partition_relative_standard_error=.005,
        observables={'total_quanta': lambda occupations: occupations.sum(axis=1)},
        resume=wl['sampling'].checkpoint,
    )
```

`matrix_sentinel.quantum_thermal` exposes the lower-level
`certify_integer_thermal_domain` and `sample_integer_canonical_thermal` APIs.
Both accept X and symmetric falling-cubic Y. The linear lower envelope includes
negative Y slices with coefficient (P-1)(P-2)/6. Nonpositive envelopes fail
explicitly. Positive polynomial convolution bounds every omitted shell up to the
largest positively certified domain within the requested cap. Independent
geometric proposals have importance weights in [0,1]; no anharmonic coefficient
is changed. The result reports separate deterministic Q/U/Cv tail bounds and
sampling standard errors. Insufficient precision is `converged=False`.

`matrix_sentinel.quantum_rewl.sample_integer_windowed_wang_landau` splits the
energy interval into fixed overlapping windows. Each independent ladder contains
one replica per window, with exchanges between adjacent windows satisfying the
full bias-ratio Metropolis condition. A quantized harmonic DOS initializes the
bias but does not change the physical energy. Slow windows receive larger
proposal budgets during adaptation; window boundaries remain fixed. Native CPU
loops parallelize across all replicas. Different ladders never exchange, so
between-ladder errors retain independent units.

By default an energy-range cut is chosen from a canonical Chernoff bound using
the same positive envelope. The omitted partition upper bound is recorded for
each temperature. Ground isolation is required for absolute DOS normalization.
Budget exhaustion prevents measurement and returns an unqualified result and
checkpoint. The legacy full-range independent-walker API remains unchanged.

### Frozen production and microcanonical callbacks

After adaptation, biases are frozen and a separate burn-in is discarded. Only
then are bin histograms and within-bin Boltzmann/energy moments accumulated.
Frozen WHAM combines overlapping windows, anchored by the isolated ground state's
known count. It does not normalize a partially covered energy range to the full
occupation count. Callback observables are evaluated on copies of integer state
batches at frozen block boundaries. Scalars, vectors, tensors and complex
components are supported; returned sample counts mask unmeasured bins. No
adaptive or burn-in observation enters a reported property. Observable sampling
is correlated and has its explicitly recorded stride; no per-component
independent error is inferred from visit counts.

Checkpoints preserve physical state, window bias, adaptation counters, RNG epoch,
frozen histograms/moments, completed measurement work and observable sums. On
resume, `measurement_steps` is the total desired frozen budget, not extra work.
Model/grid controls are signature-checked, callback names must match, and the
caller must retain the same physical callback definitions. Biases are verified
bitwise unchanged during measurement. Use safe JSON metadata plus NPZ numeric
arrays for persistence; the manuscript qualification driver demonstrates this.

The 48-mode naphthalene qualification uses two windows and eight independent
ladders, with 20 million frozen proposals per replica. Q differs from the
independent canonical production reference by at most 0.403% at 100--300 K,
with maximum WL relative standard error 0.483%. The reported energy cut has a
partition-tail bound of 1e-5 at 300 K. The canonical controller selects 39 total
quanta when all Q/U/Cv tail tolerances above are imposed; a Q-only certificate
would already accept 20. No mode, metric term, or Hamiltonian coefficient is
removed for this qualification. The frozen stage is not a radiative cascade
engine and does not infer missing molecular transition operators.
