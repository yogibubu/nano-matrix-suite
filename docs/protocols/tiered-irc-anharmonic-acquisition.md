# Primary, auxiliary and spectator modes for reaction rates

The P/A/S hierarchy and alpha/beta screen follow **Barone, Lazzari and Mendolicchio, JCTC 2026, 22, 2453–2466**, [DOI: 10.1021/acs.jctc.5c02123](https://doi.org/10.1021/acs.jctc.5c02123). They are prior work. IRC transfer checks, kinetic-error controls and auxiliary mixed-energy quartics are explicit extensions.

## Classes and acquisition

| Class | Acquisition | Potential derivative families |
| --- | --- | --- |
| Primary | Displaced Hessians | C_ija, Q_ijaa |
| Auxiliary | Displaced gradients and accompanying energies | C_iaa, Q_iaaa, Q_aaaa; mixed energy corners add Q_aabb |
| Spectator | No individual anharmonic scans | Harmonic reference with accessible P/S and A/S perturbative contributions retained |

The reactive coordinate is always primary and receives origin/plus/minus Hessians. Other primary modes add two Hessians per axis. Nominal auxiliary cost is two gradients per axis plus selected pair energies. Four new corner energies per pair yield Q_aabb with shared origin/axis energies; axial gradients alone do not provide it. Finite-step validation costs are counted separately.

Counting the reactive coordinate, the qualified H2CO path needs **one total primary in internals** and **two in Cartesians**. Reports also give the transverse count explicitly (zero and one). The `primary_modes` field of the observable classifier/path record lists transverse modes; `primary_modes_total` includes the reactive mode. The screening function includes the reactive mode in `primary_modes` and separately returns `primary_transverse_modes`.

An unscanned spectator is not a completely decoupled harmonic oscillator. `pas_coverage_projection` retains every accessible P/S and A/S cubic/quartic term. `transverse_tier_model` is a separate strict harmonic-spectator ablation; its removal of nonquadratic spectator terms is stronger than the published retained-coupling approximation. In internal coordinates that strict trial also needs the corresponding kinetic projection.

## Screening and selection

1. Use the lowest symmetry common to the entire channel, fixed at the TS and maintained through the minimum/path (Cs for H2CO). Recenter local transverse frames along IRC; do not freeze the TS Cartesian plane away from the saddle.
2. Evaluate the paper's |alpha_tau|=|rho_ii,tau/omega_tau| with its generalized potential/kinetic rho and beta_PS=sum_u |L_uP| |L_uS|. Mode columns must be normalized in a common frame; internally expressed columns must first be metric-whitened by their coordinate owner.
3. Add aligned endpoint Duschinsky information. For the same GIC functions, J_I=K_R^-1 K_TS is generally nonorthogonal. Record column norms and use explicit normalized screening weights. The raw screen is a conservative seed, not a kinetic accuracy certificate.
4. Prefer inexpensive auxiliaries. Test the auxiliary-only model, then one/two transverse primary candidates if required. Choose the least expensive passing coverage; a larger full reference is a separately charged calibration expense.
5. **Production controls for this task:** 10 cm^-1 path-energy guard (user-selected), direct rate-reduction budget 5%, separate approximately 1% numerical-domain convergence. The earlier 1 cm^-1 exploratory selection is superseded. These values are configurable, not universal constants.
6. For rate observables use log k(T) over the declared temperature/action/occupation domain. A log tolerance log(1.05) gives a symmetric multiplicative bound. Compare every reduction against the original reference so errors cannot accumulate unnoticed.
7. Validate both IRC branches at independent points. A large constant coupling may be transferred if calibrated, but constancy does not justify deleting it. A 10 cm^-1 path guard is an energy proxy; validate the actual kinetic observable too.
8. Qualify actual finite-difference derivatives, not only ideal reference projections. Retain resonances consistently and test window/basis sensitivity. Unknown measurements are NaN plus coverage masks; model zeros are explicitly declared approximations.

## API

```python
from matrix_gf import (
    screen_pas_modes, pas_coverage_projection,
    acquire_tiered_anharmonic, acquire_energy_semidiagonal_quartics,
    classify_anharmonic_modes,
)
packet = acquire_tiered_anharmonic(
    energy, gradient, hessian, origin, reaction_mode=0,
    primary_modes=[1], auxiliary_modes=[2, 3], steps=0.12,
)
pair_packet = acquire_energy_semidiagonal_quartics(
    energy, origin, [(2, 3)], steps=0.12,
)
plan = classify_anharmonic_modes(
    reference_samples, evaluate_model, reaction_mode=0,
    absolute_tolerance=rate_log_tolerances,
    projection_model="pas_coverage",
)
# evaluate_model(sample_index, cubic, quartic, tiers) returns log-rate controls.
# tiers is None for the full reference, otherwise a P/A/S dictionary.
```

`projection_model="strict"` remains available for the stronger harmonic-spectator ablation; it is not the production retained-coupling model. Kinetic geometry terms, resonances, regularization and energy origins must be consistent in each evaluator.

`auxiliary_modes` is the canonical acquisition keyword. `intermediate_modes` and `secondary_modes` remain legacy aliases. The old variation-only screen's `secondary_modes` means reference-held modes; it is not a harmonic spectator classification.

## Canonical model rates

`canonical_sctst_flux(..., spectral_backend="sparse_blocks")` constructs the exact nonzero coupling graph and diagonalizes independent resonant blocks. No magnitude pruning is used. The dense backend remains available as a numerical reference. Block memory and occupation budgets are explicit.

H2CO qualification uses a common electronic barrier, RRHO reactant partition with its ZPE, classical rigid-rotor ratio sigma_R/sigma_TS=2 and additional path multiplicity one. The stable trace has 3003 states and reactive action [-12,12]. Domain convergence meets the approximately 1% target over 500–1000 K; 1500 K remains outside this qualification. These are canonical SCTST model rates, not an absolute quantum-scattering or globally matched SCT–SCTST validation.

## Reproduction and evidence

See `docs/reports/clary_applications_20261024/PAS_PRODUCTION_QUALIFICATION.md` for the ordered scripts, measured rates, actual derivative errors, cost counts and timing scope. The current focused suite has 74 passing tests. Historical strict-projection and frozen-gauge reports remain archived with their original schemas and are not substituted for the recentered production controls.
