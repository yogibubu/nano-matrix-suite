# 4-pyrone SAM/Fermi Golden Rule calculation

System: 4-pyrone (C5H4O2, 11 atoms; 27 vibrational modes), T1 -> S0.

Composite protocol selected from the user's instruction (the paper's LC-BLYP/def2-SVP level is not reused):

1. Geometry optimization and harmonic Hessian on each surface using GDV, revDSD-PBEP86-D3/def2-TZVP. T1 is the unrestricted triplet reference.
2. B3LYP/6-31+G(d) anharmonic force-field corrections on each optimized surface. These will be aligned and projected onto the double-hybrid modal frames, retaining the inter-state Duschinsky transformation and acquired off-diagonal terms.
3. Feed the harmonic surfaces, SOC coupling, and corrected anharmonic fields into SATI's SAM/FGR rate workflow. Compare harmonic, diagonal-only and coupled-anhar models as controlled ablations.

The starting coordinates are an RDKit ETKDGv3 conformer relaxed with MMFF94, used only as the initial guess. No scientific results are claimed until the GDV jobs converge and the state/mode mapping passes checks.

Initial calculation inputs are in `inputs/`. Oracle remote root is explicitly `~/matrix` because the configured qm_root path was not present on the connected host.

## Progress and current qualification

- The revDSD S0 optimization/frequencies completed. A second revDSD T1 run restarted from a B3LYP-seeded guess and stayed in the C2v `3-A2` solution; all 27 reported harmonic frequencies are real. The earlier unconstrained revDSD T1 optimization ended in a different, symmetry-broken `3-A` solution and is excluded from the state-matched comparison.
- B3LYP/6-31+G(d) planar T1 optimization, harmonic frequencies, and `Freq=Anharmonic` completed, as did the corresponding S0 calculation. The T1 job reports 40 derivative warnings and the S0 job reports 4; the VPT2 output therefore needs qualification rather than being treated as an exact force field.
- SATI ingestion of the printed B3LYP normal QFF reproduces the GDV ground-state anharmonic potential ZPE correction to about 0.015 cm-1 for each surface. This check uses an explicitly declared `semidiagonal_model` with unprinted force constants set to zero.
- A harmonic B3LYP FGR reference was evaluated with the paper's reported SOC magnitude (46.6 cm-1) and 50 cm-1 Gaussian FWHM, retaining the Cartesian Duschinsky map. It is about 1.048e10 s-1. This is a B3LYP reference using literature SOC, not the composite rate; the numerical audit and grid diagnostics are in `results/b3lyp_harmonic_fgr_audit.json`.
- A selected-state SAM FGR attempt at the energy-conserving high-quanta region is rejected by the nonresonant VPT2 validity guard: the target-state correction norm exceeds its allowed limit (and a wider selection exceeds the support budget). It must not be reported as an anharmonic rate. The explicit failure is recorded in `results/b3lyp_sam_fgr_selected_audit.json`.

The original planar B3LYP T1 optimization used only Cs symmetry and converged to a lower-symmetry geometry. A C2v B3LYP/def2-TZVP single point was then run by Oracle at the converged C2v revDSD T1 geometry, reading the revDSD checkpoint guess. B3LYP converged to the same 3-A2 state and the same two singly occupied irreps (one B1 and one B2); the revDSD solution has the identical occupation pattern at that geometry. Thus the C2v state match is confirmed by the symmetry-resolved occupations and a direct checkpoint-seeded SCF continuation. The earlier B3LYP/Cs anharmonic calculation has excess alpha occupation 2 in A-double-prime, so it is not the C2v B1/B2 occupation and must not be combined as though it were the same T1 surface. The C2v B3LYP optimization+harmonic+anharmonic job has completed normally on Oracle; its out-of-plane imaginary mode is excluded while the 19 in-plane modes are handled with the variational GVPT2 polyad calculation documented below. Independently, energy-conserving high-quanta vibrational states still require variational treatment before an anharmonic FGR rate can be reported. See `remote_jobs.json`, `results/b3lyp_c2v_triplet_state_audit.json`, and the other result JSON files for the audit trail.

The C2v B3LYP/6-31+G(d) T1 optimization + harmonic + anharmonic job completed normally on Oracle (job `20261022-083023-gdv32-4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2`). It confirms one imaginary mode at -218.3383 cm-1, with out-of-plane displacement; Gaussian ignored this mode in its anharmonic treatment. The 19 in-plane modes are real. The reduced in-plane QFF was mapped to revDSD modes by mass-weighted Cartesian overlap (minimum matched overlap 0.9519). The initial SAM/VPT2 perturbative model passed its validity guard for 13 modes; six required variational resonance treatment. Target-directed potential-only GVPT2 polyad calculations now treat all 19 in-plane fundamentals with a total-quanta-4 basis. Widening the energy window from 500 to 700 cm-1 changed the fundamentals by less than 1e-5 cm-1; comparison to the total-quanta-3 result is also recorded in the audit. All 27 final composite frequencies are real. Out-of-plane modes retain their real revDSD harmonics. The QFF is semidiagonal (unprinted coefficients set to zero), and convergence is only claimed for this tested target-basis window, not for complete VCI. Full results are in `results/t1_composite_frequencies.json` and `results/t1_variational_gvpt2_polyads.json`; builders are `build_composite_t1.py` and `variational_t1_polyads.py`.

The S0 composite has now been built from the B3LYP/6-31+G(d) QFF and revDSD harmonic modes. All 27 modes are real and were corrected using a target-directed GVPT2 basis through four total quanta. The 500 cm-1 target window contains 7,268 candidate states; widening from 200 to 500 cm-1 changes fundamentals by at most 0.0049 cm-1. The total-quanta-3 basis differs from the selected total-quanta-4 result by up to 38.83 cm-1, so the larger targeted basis is used. Results and mode matching are in `results/s0_variational_composite_frequencies.json`; the workflow is `variational_s0_polyads.py`.

## Golden Rule status (2026-10-22)

The full molecular Golden Rule rate is **not yet computed**. The old value in `results/b3lyp_harmonic_fgr_audit.json` (1.0477e10 s-1) uses the earlier B3LYP/Cs triplet solution and is excluded after the state check identified the required C2v `3-A2` solution. The explicit SAM attempt at energy-conserving high-quanta states also failed the nonresonant correction-norm validity guard (`results/b3lyp_sam_fgr_selected_audit.json`).

The high-energy states should be handled statistically, using the existing Wang–Landau and cascade machinery where it applies. The 0 K FGR problem here has a T1 vibrational ground-state initial condition and a dense S0 product manifold; radiative cooling cascades do not directly supply these transition strengths. Wang–Landau gives the energy-resolved state density, while this FGR sum also needs the SOC-weighted T1-to-S0 transition strength as an observable for each sampled state. Existing `GVPT2_EFFECTIVE_QUANTUM_RATES` models and cascade channels are trained for intrastate radiative Einstein-A transitions, so they cannot be reused as FGR rates without a cross-surface observable and calibration.

A first **frequency-corrected harmonic proxy** is now calculated with the matched C2v revDSD geometries, full Cartesian Duschinsky map, composite fundamentals, literature constant SOC (46.6 cm-1), and Gaussian FWHM 50 cm-1. At the same paper gap of 26,887.25 cm-1 it gives 1.0414e7 s-1; at the B3LYP minimum-energy gap (26,494.85 cm-1), 1.0242e7 s-1; at the revDSD minimum-energy gap (29,781.72 cm-1), 1.2687e6 s-1. With uncorrected revDSD harmonic frequencies, the corresponding rates are 2.6796e7, 2.7058e7, and 3.3213e6 s-1. These runs use the same 2048 fs time window and 0.0625 fs time step; all report a converged Gaussian time tail. The gap dependence is substantial, so the energy-gap choice must be settled before comparing with the paper. This proxy changes vibrational energies only; it retains harmonic FC shapes and is not the full anharmonic rate. Inputs, diagnostics, and all six values are in `results/composite_frequency_fgr_proxy.json`; the reproducible calculation is `composite_frequency_fgr_proxy.py`.

The target S0 energy is about 26,050 cm-1 for the selected gap and zero-point convention. A harmonic-product counting diagnostic finds roughly 6.95e13 occupation vectors within ±21.23 cm-1 (the Gaussian sigma), confirming that state-by-state enumeration is the wrong scaling. The reproducible count is in `results/fgr_energy_shell_count.json`. The next rate calculation should use Wang–Landau/stratified sampling to estimate the energy-resolved average of the cross-surface FGR transition strength, with the same sampled states also used to quantify density-of-states and statistical uncertainty. To make that an anharmonic calculation, the sampled-state energy and transition-strength observables must come from the coupled SATI variational treatment; the four-quantum fundamental polyads alone do not cover this high-energy shell.

The paper supplies a literature SOC magnitude of 46.6 cm-1, so the first sampled calculation can retain that explicit constant-coupling assumption. The geometries and matched electronic states are already available. What remains is to connect a cross-surface FGR strength observable to the high-state sampler and validate its statistical and variational errors.

### General SATI Wang--Landau FGR implementation

The reusable implementation is in `matrix_trinity.vibronic_wang_landau`, not
in this benchmark. It samples the diagonal occupation-energy model with the
SENTINEL windowed Wang--Landau engine and accepts state-resolved transition
strengths through a callback. The default callback evaluates harmonic FC
strengths with the full Duschinsky map; `sam_vpt2_transition_strength_callback`
connects explicit-state SATI SAM amplitudes and preserves their validity
guards. Two generic regressions pass: a 2-mode harmonic WL rate agrees with
explicit TI within 0.77% on a 256-bin grid, and the 128/256-bin estimates differ
by 0.33%; a separate test checks the SAM callback and duplicate sampled states.

For the 4-pyrone attempt, assigned two-quantum GVPT2 levels supplied the
diagonal overtone corrections. The complete fitted quadratic `X` matrix has
strong negative cross terms and its certified positive-energy domain stops at
five total quanta, well below the approximately 26,000 cm-1 Golden Rule shell.
The diagonal-only projection used for this article-like baseline has a
certified 33-quantum domain, so it reaches the energy range, but it discards
polyad mixing in the energy model. Exact 27-mode Duschinsky strengths exceeded
the 500,000-integral Hermite recurrence cache during frozen measurement. The
general SATI evaluator now offers an opt-in cutoff on weak off-diagonal
Gaussian recurrence couplings and factors the resulting connected mode blocks.
At `4e-7`, this model separates into blocks of 5, 3, 9, and 10 modes; 514
off-diagonal entries are removed, with Frobenius norm `1.86e-6` and maximum
magnitude `3.90e-7`.

The first reported value, `1.7805852044e-13 s-1`, was invalidated: the sampler
collected observable strengths only once per frozen block while the DOS used
all Markov steps, leaving most energy bins without a strength estimate. The
general sampler now collects observables at a configurable stride and can bias
the frozen energy histogram toward a requested profile while WHAM removes that
bias. SATI integrates the profile-weighted strength and reports independent
ladder diagnostics, missing-bin imputation, uncertainty, and an omitted-tail
bound.

With 2,000,000 adaptation and 1,000,000 frozen-measurement steps per replica,
four ladders, `observable_stride=32`, profile floor `1e-3`, and Wang--Landau
target log factor `0.04`, the full Voigt profile gives an exploratory estimate
of `3.73e-1 s-1`, with a descriptive standard error of `3.48e-1 s-1`. The
point estimate is unchanged from the run that discarded profile values below
`1e-6` of the peak, so those discarded samples made no measurable contribution
in this run. Evaluating all such states took about five minutes and removed
the omitted-profile-tail approximation, but 42 ladder-bin means still required
pooling and the relative error remains 93%. The estimate is therefore
explicitly **unqualified**. The prior omitted-tail bound based on DOS times the
maximum possible coupling was far too loose to assess the sampled FC tail; it
has been replaced by direct evaluation of the complete profile in this audit.
This hybrid uses diagonal anharmonic energies and harmonic Duschinsky strengths,
not variational high-state wavefunctions. Energy-bin refinement also remains
unqualified: at 2048 bins frozen WHAM did not converge, while at 8192 bins
adaptation did not converge. The earlier high-quanta SAM target failed its
perturbative norm guard and requires variational state treatment. Radiative
cascade rates remain useful for intrastate relaxation but do not supply the
cross-surface FGR observable.

The general SATI sampler now offers a reversible multi-quantum proposal
mixture. At probability `p`, a step changes two quanta in one mode or one
quantum in each of two modes; inverse moves are sampled with equal probability.
The benchmark keeps the established `p=0` default; nonzero values are opt-in
and per-ladder acceptance rates are recorded for both proposal classes. Trials
at `p=0.02` did not yield a complete frozen measurement within the current
budget (one run adapted but missed the ground-energy bin), so there is not yet
evidence that these moves improve this rate calculation. The archived
full-profile result above predates this sampler option.

Long runs can save their generic SATI checkpoint with `--checkpoint-file` and
continue it later with `--resume-checkpoint`. When continuing a frozen
measurement, set `--measurement-steps` to the new cumulative total; the saved
sample counts and frozen biases are restored and only the additional steps run.
The checkpoint is compressed NPZ with a JSON manifest and does not use pickle.

The frozen calculation has now been continued from 1,000,000 to 2,000,000
steps per replica using `results/wang_landau_fgr_resume.npz`, with the same
four ladders, stride 32, and base proposal mix. The reports are
`results/wang_landau_fgr_measurement_1m.json` and
`results/wang_landau_fgr_measurement_2m.json`. The continued central estimate
increases from 0.373 to 476.252 s-1, while its descriptive standard error
increases to 503.123 s-1 (106% relative error). Missing ladder-bin means
decrease from 42 to 5, but one ladder dominates the integrated strength.
Thus extra sampling improves coverage while exposing severe rate instability;
the 2-million-step result remains explicitly unqualified. The saved checkpoint
records the cumulative 2,000,000 frozen steps per replica and can be extended
again without repeating adaptation.

Direct strength importance sampling is available with `--estimator
occupation_importance`. The generic SENTINEL proposal uses product Poisson and
geometric distributions; SATI determines means from the harmonic coordinate
transformation, tilts to the vibronic origin, and adapts them in two separate
pilot rounds. Production retains a 10% mixture of the original proposal to
limit overconcentration after sparse pilots. Every sample is divided by the
complete proposal probability and pilot samples are excluded from the rate.

Two independent runs of 800,000 production proposals give
`7.55e6 +/- 0.73e6 s-1` (seed 61453) and `6.81e6 +/- 0.94e6 s-1`
(seed 91827), with an equal-weight mean of `7.18e6 +/- 0.59e6 s-1`.
The runs agree within their estimated errors, but individual samples still
carry 4.4% and 6.4% of the respective totals, so both fail the precision gate.
These are **unqualified finite-domain hybrid estimates**, retaining the same
occupation cutoff, energy limit and harmonic recurrence truncation as the WL
comparison. Individual reports and the comparison audit are saved in
`results/occupation_importance_defensive_800k_seed61453.json`,
`results/occupation_importance_defensive_800k_seed91827.json`, and
`results/occupation_importance_comparison.json`.

The manuscript instead reports `1.43e8 s-1` harmonically and `4.94e4 s-1`
with all one-dimensional modes anharmonic (about 2,900-fold suppression).
Treating just modes 20 and 23 anharmonically gives `2.93e4 s-1` (Table 2).
Its analysis attributes the suppression primarily to high-quantum overlap
changes, with a much smaller DOS change. The earlier SATI hybrid changes the
energies but keeps harmonic FC wavefunctions, so it does not yet test that
mechanism. Adding variational anharmonic overlaps while retaining Duschinsky
mixing is the next physical requirement; sampling convergence alone cannot
substitute for it. The manuscript's harmonic reference also differs from ours
(`2.68e7 s-1`), so the two absolute rates must not be treated as a matched pair.

Genuine finite variational overlaps are now calculated by
`run_variational_overlaps.py`, using general TRINITY APIs. The bare potential
has revDSD harmonic frequencies and B3LYP F3/F4 transported with the aligned
mass-weighted modes and dimensionless frequency scaling. Only positive,
in-plane B3LYP source modes enter the declared semidiagonal potential model.
The overlap recurrence retains the complete 27-mode revDSD Duschinsky map;
all inactive modes are in their harmonic vacuum for this audit.

For the S0 mode 23 block and its dominant T1 partner (also mode 23), the
single-mode, energy-ordered level comparison is:

| Final level | Harmonic squared overlap | Variational squared overlap | Variational / harmonic |
| --- | --- | --- | --- |
| 6 | 2.2266e-3 | 3.7656e-4 | 1.6912e-1 |
| 10 | 1.5358e-5 | 3.0271e-8 | 1.9710e-3 |
| 12 | 9.4582e-7 | 6.7392e-11 | 7.1252e-5 |
| 14 | 5.0600e-8 | 1.5096e-13 | 2.9833e-6 |

The level-12 overlap is therefore suppressed about 14,000-fold, whereas its
excitation energy changes from 20,867.54 to 20,829.39 cm-1 (0.18%). Its
squared overlap changes by only `1.3e-11` relatively between cutoffs 48 and 64.
This is a wavefunction effect that the previous energy-only hybrid could not
represent. The result is saved in `results/variational_overlap_mode23.json`.

A coupled active block containing S0 modes 20 and 23 is also calculated,
with dominant T1 partners 10 and 23 selected from the full Duschinsky map.
These are surface-specific normal-mode labels, not the manuscript's shared
coordinate labels. Cutoff 24 is insufficient for the 240 final eigenstates;
between cutoffs 40 and 48 their energies change by at most `6.12e-8 cm-1`.
The full cutoff audit is saved in `results/variational_overlap_modes20_23.json`.
These audits are selected channels, not total rates: the large Duschinsky
mixing also makes expansion of the initial active space important, and the
sum over excited harmonic spectators must use the actual variational
eigenenergies. This summation is implemented below. The paper's total-rate
suppression is not inferred from these selected overlap ratios alone.


### Variational active states with excited harmonic spectators

`run_variational_spectator_fgr.py` now uses the general TRINITY
`VariationalSpectatorObservable` and `variational_spectator_nonradiative_rate`
APIs. For every sampled spectator occupation, all selected active eigenlevels
are summed explicitly with their actual variational energies and amplitudes.
SENTINEL samples only harmonic spectators. The paired harmonic calculation uses
the same draws, gap, linewidth and finite spectator domain. This replaces the
previous harmonic-overlap, anharmonic-energy proxy for the selected active modes.

The H0 frequencies remain unmodified revDSD values; transported B3LYP F3/F4
supply the bare anharmonic potential. The finite spectator domain is
`sum(n_s)<=33` and spectator energy below approximately 26,114 cm-1. This bound
does not apply to the combined active and spectator harmonic occupations.
The initial state is the variational active ground state with harmonic-vacuum
spectators; active/spectator anharmonic couplings are omitted.

The full Duschinsky Gaussian generator is constructed. Production uses the
explicit `matrix_zero_tolerance=1e-5` approximation to remove weak off-diagonal
entries and factor the recurrence into four components. The removed matrix
Frobenius norm is `2.2169e-5`. This is an approximation, not an exact full-map
production calculation. A smaller threshold leaves a connected 54-variable
generator and exceeds the declared grid budget for the coupled active block;
that failed run is saved without inferring a rate or dropping sampled states.

Controls against the exact recurrence give maximum absolute overlap-amplitude
errors of `5.62e-16` for the one-mode block and `6.81e-8` for the two-mode block
(relative overlap Frobenius errors below `7e-7` in the latter controls).
Fixed spectator configurations give maximum absolute rate errors of
`4.03e-8 s-1`. These selected controls do not bound the error of the full sum.
For the one-mode production with identical draws, changing the threshold from
`4e-7` to `1e-5` changes the anharmonic estimate by only `6.4e-5 s-1`.
A separate identical-draw cutoff comparison, initial/final cutoffs 24/48 versus
32/64, changes its spectator-summed anharmonic rate by less than `1e-14`
relatively; these short runs are basis controls, not main rate estimates.

With only S0 mode 23 active, the 524,288-proposal run gives
`(1.901 +/- 0.184)e6 s-1` anharmonically and
`(25.505 +/- 0.944)e6 s-1` for its paired harmonic reference; the ratio is
`0.07454 +/- 0.00664` (descriptive paired error). The independently calculated
harmonic TD reference is `26.7958965e6 s-1` and is compatible with the sampled
reference. The earlier independent 65,536-proposal seeds give anharmonic rates
`1.522e6` and `1.716e6 s-1`; the longer run shares seed 61453 with the former
and must not be counted as independent evidence in a pooled mean.
The longer run still fails the precision gate: anharmonic effective sample size
is 163.5 and the largest contribution is 3.62% of the total (required <=1%).
Its statistical error does not include model or finite-domain errors.

Reports are `results/variational_spectator_mode23_blocks4_524k_seed61453.json`,
`results/variational_spectator_mode23_energytilt_65k_seed91827.json`,
`results/variational_spectator_mode23_basis48_check.json`, and
`results/variational_spectator_mode23_basis64_check.json`.

For the coupled S0 modes 20+23, with T1 partners 10+23, two independent
65,536-proposal runs give:

| Seed | Anharmonic rate / s-1 | Paired harmonic rate / s-1 | Anharmonic / harmonic |
| --- | --- | --- | --- |
| 61453 | `(2.938 +/- 0.231)e6` | `(27.266 +/- 2.128)e6` | 0.10777 |
| 91827 | `(3.298 +/- 0.213)e6` | `(33.168 +/- 5.331)e6` | 0.09945 |

The independent anharmonic estimates differ by 1.15 combined standard errors.
Their equal-weight mean is `(3.118 +/- 0.157)e6 s-1`; this summarizes only
sampling uncertainty within the declared finite model. Both fail at least one
precision criterion. The paired harmonic estimates are compatible with the TD
reference within their sampling errors. The two-mode rate is higher than the
one-mode estimate, so active-space convergence has not been demonstrated.

These calculations implement the missing spectator sum but **do not reproduce
the manuscript's total-rate suppression**. Strong suppression of individual
high-quantum overlaps is insufficient evidence for a corresponding total rate.
Our surface-specific active blocks with Duschinsky and active intermode coupling
differ from the manuscript's independent anharmonic modes in shared coordinates;
these runs do not isolate which physical difference determines the discrepancy.
Further qualification requires larger active spaces on both surfaces (including
initial Duschinsky partners), spectator-domain extension, control of omitted
anharmonic couplings, and better rare-event sampling. Increasing Monte Carlo
length alone does not qualify the finite active model.

The two-mode reports are
`results/variational_spectator_modes20_23_blocks4_65k_seed61453.json` and
`results/variational_spectator_modes20_23_blocks4_65k_seed91827.json`.
The comparison, source hashes, numerical controls, manuscript values and
remaining limitations are saved in `results/variational_spectator_comparison.json`.
The general implementation is covered by six targeted tests, including an
explicit spectator-state sum, the harmonic limit, a coupled active block and
Gaussian-component normalization; the related targeted suite passes 22 tests.


### Active-space expansion and local-potential confinement

The benchmark driver accepts independent `--active-s0` and `--active-t1`
lists. It also exposes a final HO excitation-energy cutoff, state/memory
budgets and explicit common spectator-domain and proposal-tilt controls.
A shared seed alone is insufficient for a paired initial-space comparison:
automatic proposal tilts change when variational ZPE changes.

The full Duschinsky map shows that T1 mode 23 projects 58.97% onto S0 mode 22
and 40.86% onto S0 mode 23 (squared coefficients). Conversely, S0 mode 23
projects 40.86% onto T1 mode 23, 37.13% onto T1 mode 19 and 15.09% onto
T1 mode 21. S0 mode 20 projects 41.66% onto T1 mode 10 and 38.36% onto
T1 mode 20. This makes a one-to-one active-mode assignment insufficient.

The general `audit_quartic_confinement` API now searches polynomial-equivalent
positive Gram representations and records explicit negative directions when
found. For the expanded composite S0 block 20/22/23, a positive Gram has minimum
eigenvalue 14.93 cm-1. Expanded T1 blocks 10/20/23, 10/21/23 and 10/22/23 also
pass, with minima 5.29, 5.96 and 1.87 cm-1. The Gram redistribution leaves the
quartic unchanged; sampled polynomial-identity residuals are below `1.4e-15`.

However, T1 block 10/19/23 has the normalized negative quartic direction
`(-0.55234231, 0.54324014, -0.63230382)`. Along it, with dimensionless radius r,
the local potential is approximately
`648.198 r^2 + 27.8404 r^3 - 0.720326 r^4 cm-1`.
Thus this declared composite local quartic is globally unbounded. This is not
evidence of a globally unstable molecular PES or a different electronic state.
It can reflect the high-displacement limitations of the local/incomplete quartic
model. The globally lowest variational state is not used for this expansion;
no sextic stabilization, coefficient deletion or HDC completion is introduced.
The potential and full mode-map evidence are saved in
`results/variational_active_expansion_confinement.json`.

For the confined T1 expansion 10/23 -> 10/20/23, the fixed-proposal
8,192-draw comparison gives a rate change `-77,783 +/- 84,062 s-1` (-2.81%).
The harmonic reference is identical on these paired draws. Increasing the
initial shell cutoff from 12 to 16 changes the expanded rate by only 4.96 s-1
(1.85e-6 relatively), and the ground-state outer-shell probability decreases
from `5.48e-10` to `5.54e-13`. The common-domain reports are
`results/variational_expand_base_8k_seed27613.json`,
`results/variational_expand_t1_12_paired_8k_seed27613.json`, and
`results/variational_expand_t1_16_paired_8k_seed27613.json`.
This comparison does not qualify larger T1 spaces containing mode 19.

On S0 the block 20/22/23 is solved with the general energy-bounded variational
basis: complete states inside both `sum(n)<=40` and the declared harmonic
excitation-energy bound. The quadratic/cubic/quartic polynomial is projected
without removing couplings. The final 1,000 variational levels cover the
vibronic origin plus eight Gaussian standard deviations. The first identical-
draw comparison between 38,000 and 42,000 cm-1 energy bounds changes the
spectator-summed rate from 184,091 to 183,330 s-1 (0.41%). These short runs have
only about five effective samples and are basis-sensitivity controls, not
qualified rate estimates. Expanded production and a 46,000 cm-1 basis control
are discussed below.

Exact overlap checks for these enlarged S0 spaces have maximum amplitude error
`9.85e-8` for the explicit `1e-5` Gaussian matrix threshold. Failed individual
exact controls are marked as unevaluated when their grid budget is exceeded.
A production grid-budget failure still invalidates the entire run and produces
no inferred rate. Larger-budget retries are saved separately, without replacing
failed-run evidence.


The completed 46,000 cm-1 basis control has 4,490 HO states and gives
183,312.61 s-1 on the same 4,096 draws, versus 183,330.06 at 42,000 cm-1
(3,465 states) and 184,091.04 at 38,000 cm-1 (2,611 states). The last change is
0.00952%. The maximum outer energy-layer probability over all 1,000 selected
levels decreases from 0.278 to 0.0510 to 0.00990. This is rate sensitivity on
these fixed draws, not a uniform bound on every eigenstate or channel. The
46,000 cm-1 retry is saved in
`results/variational_expand_s0_46k_4k_grid128_seed27613.json`.

A second confined T1 expansion, adding mode 21 instead of 20, changes the
paired short-run rate by `+256,453 +/- 114,565 s-1` (+9.27%). It is recorded in
`results/variational_expand_t1_21_paired_8k_seed27613.json`; this run does not
establish initial-space convergence while the larger mode-19 contribution is
absent.

With both spaces enlarged, S0 20/22/23 and T1 10/20/23, the fixed common
spectator proposal gives 187,845.50 s-1, compared with 183,330.06 for the same
S0 block and T1 10/23. The paired change is `+4,515 +/- 3,339 s-1` (+2.46%).
The corresponding harmonic reference is identical to floating-point precision.
The report is `results/variational_expand_both_4k_grid128_seed27613.json`.
Its full variational exact-kernel controls exceed the 32-million-entry control
budget and are explicitly marked unevaluated. Separate selected HO coefficient
matrix controls for these three-mode spaces give maximum amplitude error
`5.76e-8` and relative Frobenius error below `1.27e-7`, recorded in
`results/variational_expansion_gaussian_controls.json`. Those controls do not
certify the integrated variational rate error.

The 8-million-entry production budget is insufficient for several expanded
runs, including the longer 65,536-draw runs. Their original reports retain
`incomplete; no rate inferred`. The successful basis and joint-space retries
use a 128-million-entry grid budget; no change is made to the potential,
Gaussian threshold, sampler weights or accepted physical domain.


The larger-budget S0 production runs have now both completed:

| Seed | Proposals | Anharmonic / s-1 | Paired harmonic / s-1 | Ratio |
| --- | --- | --- | --- | --- |
| 61453 | 65,536 | `144,686 +/- 17,193` | `25,922,384 +/- 1,377,787` | 0.005582 |
| 91827 | 65,536 | `156,465 +/- 36,739` | `26,816,920 +/- 2,921,819` | 0.005835 |

The independent anharmonic estimates differ by 0.29 combined standard errors.
Their equal-weight mean is `150,575 +/- 20,282 s-1`; the corresponding harmonic
mean is `26,369,652 +/- 1,615,187 s-1`, compatible with the independent TD
reference `26,795,896.5 s-1`. Thus the finite S0 20/22/23 model shows about
175-fold suppression relative to its paired harmonic mean, or 178-fold relative
to the TD reference. The previous S0 20/23 finite model gave approximately
`3.12e6 s-1`, so the enlarged S0 active space changes the result substantially.
The short joint-space calculation suggests a much smaller further change from
adding T1 20, but does not substitute for longer production in that space.

**These remain provisional finite-model estimates.** Anharmonic effective sample
sizes are 70.7 and 21.1; the largest contributions carry 9.8% and 21.0% of the
respective totals. Both runs fail the precision gate. Agreement of two seeds
and small basis sensitivity do not remove these rare-event limitations.
The quoted combined error describes sampling only, not missing active modes,
finite spectator domain, weak Gaussian edges or local-PES errors.
The manuscript's three-to-four-order suppression is still not reproduced.
Initial T1 mode 19 is the next major physical missing direction; treating a
localized state of the unbounded local quartic requires a distinct controlled
local-state method, or a better supported potential, rather than its global
ground state. This issue does not establish that the molecule or electronic
state is unstable.

Reports:
`results/variational_expand_s0_42k_65k_grid128_seed61453.json` and
`results/variational_expand_s0_42k_65k_grid128_seed91827.json`.
Run `python benchmarks/sati_4pyrone_composite/summarize_variational_active_spaces.py`
to regenerate `results/variational_active_space_comparison.json`, including
verified common-draw comparisons, basis controls, source hashes, implementation
hashes and explicit remaining limitations. The generic computational changes
are in TRINITY; the benchmark script supplies molecule-specific inputs and
writes the comparison.


### T1 mode 19: controlled local state

The missing T1 10/19/23 block is now usable through a distinct local-state
calculation. The global bare-quartic solver retains its rejection of this
unbounded polynomial. `solve_local_quartic_ground_state`, in general TRINITY,
solves the same `H0+V3+V4` inside a declared box with Dirichlet boundaries,
using a matrix-free sine spectral kinetic operator. The coefficients are
unchanged; no HDC completion or higher-order stabilization is added. The box
is a local boundary-value problem, not a globally corrected molecular PES or
an estimate of the resonance lifetime.

`qualify_t1_local_state.py` checks the force-field transport and independent box,
grid and HO-projection controls. The negative ray coefficient is already present
in the declared source B3LYP polynomial: direct source contraction gives the
same `-0.7203257652 cm-1` quartic coefficient as the transported revDSD block,
with difference `5.6e-16 cm-1`. Important negative contributions arise from mixed
source quartics, including 13/13/23/23 and 13/13/19/23. The transport is therefore
not the source of this negative direction; the instability concerns extrapolating
the local quartic globally, not a negative harmonic frequency of mode 19.

The local T1 active ground energy is `1887.7937732809 cm-1`, compared with
harmonic active ZPE `1882.6376555 cm-1` (shift `+5.1561177809 cm-1`). These energies
refer only to modes 10/19/23; harmonic spectator ZPE is added by the usual
embedding before constructing transition energies.

| Control | Energy change / cm-1 | Squared wavefunction overlap |
| --- | --- | --- |
| Box half-width 4 -> 5, step 0.25 | -0.00218 | 0.999999885 |
| Box half-width 5 -> 6, step 0.25 | -6.24e-7 | 0.999999999982 |
| Box half-width 6 -> 7, step 0.25 | -3.82e-11 | 0.999999999999999 |
| Step 0.25 -> 0.20 at half-width 6 | +8.41e-12 | 0.999999999999999 |

The probability in the outer 20% of the half-width-6 box is `2.56e-11`; it is
`1.60e-14` at half-width 7. The selected state is localized near the origin,
with second moments `(0.4869, 0.4997, 0.5037)` in dimensionless coordinates.
The complete HO shell projections retain norms `0.99999999999923` (cutoff 12)
and approximately one (cutoffs 16 and 20, within grid quadrature roundoff).
The squared projected-state overlaps are `1-7.8e-13` for 12 -> 16 and
`1-2.2e-15` for 16 -> 20. All individual coefficients are retained.

Qualification reports are `results/t1_local_state_qualification_ho12.json`,
`results/t1_local_state_qualification_ho16.json` and
`results/t1_local_state_qualification_ho20.json`, with compressed state files,
field and source hashes, accepted local-state files and numerical criteria.
Only the sufficiently large-box states are accepted by the benchmark FGR driver;
preliminary small-box states do not inherit this qualification. The driver also
requires the actual state checksum, active modes and field fingerprint to match.

These controls resolve the numerical obstruction to including T1 mode 19 in
a localized initial vibrational state. They do not certify the global polynomial,
its physical accuracy outside the local well, a resonance lifetime or the full
molecular transition rate. The existing rare-event and active-space limitations
remain applicable to rates computed using this state.


A first identical-draw FGR comparison using the qualified local T1 10/19/23
state (HO projection cutoff 12) gives `192,416 +/- 75,794 s-1`, versus
`183,330 +/- 79,773 s-1` for the earlier T1 10/23 state on the same draws.
The paired difference is `+9,086 +/- 28,794 s-1` (+4.96%). This short 4,096-draw
comparison fails the existing rare-event precision gate; it shows successful
integration of T1 19, not a qualified molecular rate. The harmonic reference is
identical to the previous one on these draws. Its report is
`results/variational_t1_19_local_ho12_4k_seed27613.json`.

Two active initial B2 directions make the overlap recurrence much more costly.
The general kernel now caches independent Gaussian-component factors using
unique local occupation rows and inverse mappings, with a 64 MiB factor budget
and a 4,096-entry limit. This retains all coefficients and the same matrix
threshold. Selected full coefficient-matrix comparisons give identical direct
and cached amplitudes; controls are recorded in
`results/t1_local_component_cache_control.json`. These are numerical cache
controls, not a new bound on the weak-edge approximation or total rate.


The direct HO-cutoff-16 comparison has completed as well:
`results/variational_t1_19_local_ho16_4k_seed27613.json` gives
`192,446 +/- 75,816 s-1`. Relative to cutoff 12, the common-draw change is
`30.02 +/- 24.43 s-1`, or 0.01560%. Relative to the earlier T1 10/23 state on
identical draws, including T1 19 changes the rate by
`+9,116 +/- 28,806 s-1` (+4.97%). These uncertainties are paired replica errors,
not physical or total-rate uncertainty bounds. This resolves the required
local-state projection control without claiming stochastic convergence.

The consolidated outcome is saved in `results/t1_mode19_resolution.json`, with
source-transport checks, domain/grid/HO comparisons, local-state file links,
paired rate comparisons and final implementation hashes. The global bare
quartic solver's confinement requirement remains in force; use of the local
state is explicit and cannot silently replace a global bound-state calculation.


The component-factor cache is experimental and opt-in via
`--cache-gaussian-components` (general API `cache_gaussian_components=True`).
The default remains the direct recurrence used in the completed physical
comparisons. Selected matrices are identical between the paths; no overall
performance gain or production-rate qualification is inferred from those
selected controls. A redundant full cached replay was stopped after both
complete direct references became available; its status is recorded in
`results/t1_local_cached_replay_status.json`, without inferring a rate.


### Frozen external-pilot sampling with T1 19 included

The general rate API now exposes explicit spectator proposal means, a separate
broad proposal and its mixture fraction. The benchmark fits the main modal means
from the completed, independent 4,096-draw local-T1 report (seed 27613), retaining
20% of that report's broad energy-tilted proposal. Both Poisson and geometric
families and their full mixture probabilities remain in the existing SENTINEL
estimator. The pilot values are excluded from the production average. The local
T1 HO projection cutoff is 12, whose paired cutoff-16 rate control was 0.016%.
No force-field, linewidth or overlap approximation changes in this sampling step.

Two independent 2,048-proposal streams give:

| Seed | Anharmonic rate / s-1 | Relative error | Effective samples | Largest weight |
| --- | --- | --- | --- | --- |
| 61453 | `147,589 +/- 13,719` | 9.30% | 156.5 | 3.37% |
| 91827 | `183,673 +/- 22,398` | 12.19% | 65.1 | 8.93% |

Their combined estimate is `165,631 +/- 12,824 s-1` (7.74% relative error),
but the largest pooled weight is 4.95%, so the precision gate remains false.
The sampled harmonic mean is `26,135,268 +/- 2,548,705 s-1`, consistent with the
independent TD reference. The comparison is saved in
`results/t1_local_sampling_2k_comparison.json`.
Longer streams with the same seeds are nested extensions, not independent
additional estimates to pool with these short runs.

The optional general `persistent_cache_path` stores paired scalar observables
in SQLite, keyed by a complete finite-model fingerprint and spectator occupation.
The two processes share `results/t1_local_observables.sqlite`; random draws and
importance weights remain separate. A complete replay of seed 61453 produces
identical rate and replica estimates, with 1,524 persistent hits and zero
recomputed spectator configurations. The evidence is
`results/t1_local_persistent_replay_control.json`. This also avoids losing costly
overlap evaluations when a future stream must be restarted after a grid-budget
failure. An incomplete stream still supplies no inferred rate.


An alternative frozen proposal was also fitted from the earlier, longer S0
20/22/23 audit with the smaller initial T1 space. Only its modal sampling means
are reused: the production observable is still evaluated with the qualified
local T1 10/19/23 state and has the same persistent model key. Seed 193591 gives
`191,348 +/- 11,109 s-1` on 4,096 proposals. This is a proposal-sensitivity
control, not a replacement of the current physical model or an extra stream to
silently pool with nested main runs. Its report is
`results/t1_local_alternate_pilot_4k_seed193591.json`.

### Longer streams and residual-tail sampling

The nested 32,768-proposal extensions of seeds 61453 and 91827 give a pooled
`181,085 +/- 5,620 s-1` (3.10% relative standard error). The largest pooled
weight is still 1.29%, above the 1% precision criterion. The sampled harmonic
reference is `26,794,793 +/- 1,161,591 s-1`, consistent with the independent
TD value `26,795,896 s-1`. See `results/t1_local_sampling_32k_comparison.json`;
the earlier 2k streams must not be counted again.

A catalogue frozen before new production contains 31,652 exactly evaluated
spectator configurations. SENTINEL can sum this fixed support deterministically
and sample only its complement, retaining zero residuals for draws in the
catalogue and the full normalized proposal probability. Two independent
8,192-proposal residual streams (448631 and 661117) give
`192,240 +/- 13,710 s-1`, but residual ESS is only 45.3 and the largest adjusted
weight is 6.15%. Subtraction of known contributions therefore does not itself
establish convergence. See `results/t1_local_residual_8k_comparison.json`.

The large weights arise from under-proposed simultaneous spectator excitations,
including modes 3/7/10 and 4/15/18/21/24. The current sampling step fits modal
means to the *residual* weighted occupations of the completed seed 661117
pilot (`--proposal-statistic residual`), retaining 20% of its original fitted
proposal as a defensive component. The original residual means can be
reconstructed from the total weighted moments minus the frozen-support moments;
new reports retain them directly in the general SENTINEL estimator.

Before these new independent streams, the enlarged catalogue was frozen as
`results/t1_local_known_support_37370.npz`, with all six contributing training
seeds recorded in its manifest. Its deterministic anharmonic contribution is
`103,169.252 s-1`. This support is immutable during production; newly computed
values may enter the persistent cache without changing the estimator's fixed
support. Neither the pilot samples nor the catalogue-selection streams are
included in the new production average. The physical model is unchanged.

The first two tail-adapted streams (seeds 111448 and 112661, 8,192 draws each)
give `212,313 +/- 12,014 s-1`. Their difference is 0.75 combined standard
errors, but the largest pooled weight is 4.42%; residual ESS is 100.1.
The harmonic estimate is `25,803,683 +/- 618,977 s-1`. The complete report is
`results/t1_local_residual_tail8k_comparison.json`. These are intermediate
results, not a precision-qualified final rate.

The nested 32,768-draw extensions give `203,566 +/- 6,307 s-1`
(3.10% relative standard error). The two seeds differ by 1.12 combined
standard errors, residual ESS is 252.4, and the largest pooled weight is 2.63%.
The harmonic estimate is `26,284,756 +/- 590,818 s-1`, with residual ESS 53.5.
Both precision gates remain false. See
`results/t1_local_residual_tail32k_comparison.json`; this supersedes the
8k estimate for these same streams, without adding those draws twice.

### Completed tail-adapted production: 262,144 proposals

The final nested extensions contain 131,072 proposals per seed, each split
into eight independent replicas. The catalogue of 37,370 known configurations
and the proposal remain unchanged throughout the 8k/32k/128k sequence.

| Channel | Pooled rate / s-1 | Relative standard error | Residual ESS | Largest adjusted weight |
| --- | --- | --- | --- | --- |
| Anharmonic | `197,092.85 +/- 2,480.77` | 1.259% | 1,425.6 | 0.678% |
| Harmonic | `26,718,665.95 +/- 411,116.09` | 1.539% | 181.3 | 0.520% |

Both **pooled finite-domain precision gates pass**. The two anharmonic seed
estimates are `195,170 +/- 3,144` and `199,016 +/- 3,838 s-1`, separated by
0.78 combined standard errors. The pooled harmonic estimate differs from the
independent TD reference by only 0.19 standard errors. Individual seed precision
gates do not all pass: in particular, the largest anharmonic weight in each
separate seed is about 1.34%. The passing criterion applies to the combined
262,144-proposal estimate, not to either seed in isolation.

The final report is `results/t1_local_residual_tail128k_comparison.json`, with
both complete stream files and their cache/model evidence. Earlier short runs
are nested controls and are excluded from its pooled sample count. Reported
errors are statistical standard errors, not physical-model uncertainty bounds.
This completes the declared sampling step for the fixed active spaces and
spectator domain. It does not certify unvisited-tail completeness, domain or
active-space convergence, the local quartic's physical accuracy, omitted
anharmonic couplings, or the weak Gaussian-edge approximation. The full
molecular rate remains unqualified (`transition_rate_converged=false`).

### Spectator-domain verification after production

Replaying both 131,072-draw streams with `N_s<=60` and `E_s<30,000 cm-1`
retains additional configurations but leaves every reported rate and replica
estimate unchanged at floating-point summation precision. Replays with
`N_s<=45` and the original `E_s<26,113.876978447453 cm-1` do so as well.
Common proposals, seeds, replica sizes and model fingerprints are checked.

Zero observed changes alone are insufficient to bound an unsampled tail.
The general `gaussian_number_moment` tool analytically sums all final HO
occupations for the finite initial state, including the actual `1e-5`
thresholded Gaussian generator. Its zero-weight transformed norm is
`1.000000000002789`; the unthresholded norm is `1.000000000000016`.
Mehler contractions also reproduce the analytic number-state and squeezed-vacuum
moments to floating-point precision in `results/gaussian_number_moment_controls.json`.

At `r=exp(0.75)`, the exact finite-state number moment is `6.3314268391`.
Combining the Markov bound `r^(-(Q+1))*M(r)` with the peak Gaussian rate
profile gives an omitted-rate upper bound of `2,575.39 s-1` for `Q=33`,
but only `0.31783 s-1` for **Q=45**. The independently bounded energy tail
above the original edge contributes at most `0.60783 s-1`. The conservative
union bound at Q=45 is therefore **0.92566 s-1**, below 0.0005% of the
197,092.85 s-1 current finite-model rate. Q=45 is adopted for subsequent
comparisons. The earlier Q=33 numerical result is unchanged; its analytic
occupation bound was simply less restrictive.

Targeted numerical tail sampling at `34<=N_s<=60` uses two different
soft-mode-weighted proposals. Estimates are `1.5e-20 +/- 1.1e-20 s-1` and
`4.5e-12 +/- 4.5e-12 s-1`; their relative precision is low and they are not
used as tail certificates. The analytic bound includes occupations beyond 60.

See `results/t1_local_spectator_domain_audit.json` and `audit_spectator_domain.py`.
The bound concerns the fixed finite initial wavefunction and overlap model,
with constant SOC and the stated Gaussian linewidth. It does not certify
active-space completeness, missing QFF terms or molecular-model accuracy.
The analytic expressions are evaluated in ordinary floating-point arithmetic,
without interval arithmetic enclosures.

### Initial active-space control: adding T1 mode 20

Duschinsky-weight screening selects T1 20 as the next omitted partner
(weight 0.38356 onto the current S0 active block). The unchanged four-mode
quartic remains globally unbounded, so the general local-state solver is used.
For T1 10/19/20/23, box 6/grid 47 gives `2571.2193334744 cm-1`.
Box 7/grid 55 changes this energy by `-2.59e-11 cm-1`; refining box 6 to
grid 55 changes it by `5.46e-12 cm-1`. Squared projected-state fidelities
exceed `1-1.2e-15`, and outer-box probabilities are below `4.8e-11` for the
accepted states. The box-5 preliminary state is recorded but not accepted.
See `results/t1_local_10_19_20_23_qualification_ho12.json`.

The general projection reducer retains `0.9999999991934` of the normalized
HO-cutoff-12 state at cutoff 8 (495 coefficients), versus
`0.9999999999881` at cutoff 10 (1,001 coefficients). Every coefficient inside
each complete shell is retained. On 8,192 identical draws, increasing 8 -> 10
changes the rate by `245.87 +/- 195.82 s-1`, or `0.127% +/- 0.100%` using
paired replica statistics.

Two independent, fully paired 8,192-draw comparisons of the original T1
10/19/23 state with T1 10/19/20/23 give a pooled change
`-7,083.65 +/- 1,093.71 s-1`, or **`-3.366% +/- 0.352%`**.
The frozen proposals, spectator axes, electronic sources, domain and harmonic
replica estimates are identical. These calculations use ordinary full
observables on both sides, avoiding a mismatch of known-support subtraction
in the paired difference. They establish sensitivity to T1 mode 20; they do
not establish convergence of the resulting four-mode initial space.

For the new cutoff-8 initial state, the same analytic domain method bounds
the omitted rate at Q=45 by `2.89561 s-1`, far below the measured active-space
change. See `results/t1_local_active_extension_domain_bounds.json`.
The consolidated verification is `results/t1_local_domain_active_verification.json`.

### Final active-space control: adding S0 mode 19

The next omitted S0 Duschinsky partner is mode 19 (weight 0.28799 onto the
current T1 active block). The S0 19/20/22/23 quartic passes the existing
confinement certificate. Energy-bounded bases of 30,000 and 34,000 cm-1 contain
8,296 and 13,109 HO states. Each calculation retains 6,000 eigenlevels and
covers the required origin-plus-eight-sigma window. An earlier 4,500-level
setup did not cover it and is retained only as insufficient setup evidence,
not a production-rate estimate.

The large 34k solve uses opt-in exact real arithmetic. A control on the same
four-mode field in an identical 210-state basis gives maximum real/complex
energy difference `1.82e-11 cm-1` and squared eigenvector fidelity above
`1-1.8e-15`. See `results/s0_four_mode_real_arithmetic_control.json`.
The earlier unfinished complex 34k attempt was stopped for this retry;
`results/s0_four_mode_complex_retry_record.json` records that no rate was
inferred from that interrupted attempt. Final states are saved with field
fingerprints for subsequent controls.

The first 1,024-draw common-proposal comparison of the two bases gives
`-23,418 +/- 18,604 s-1`; one rare event makes its error too large to
establish basis convergence. The general SENTINEL paired-difference sampler
replays both complete references, retains their covariance, and fits a new
proposal to the absolute basis change. Two independent 2,048-draw production
streams (831733 and 831737) exclude the 1k pilot and give:

**34k minus 30k basis change: `-32,339 +/- 3,037 s-1`.**

The pooled absolute-change ESS is 453.5 and the largest absolute-change weight
is 1.27%. The descriptive replica-t interval is approximately
`[-38,813, -25,865] s-1`. These diagnostics establish substantial remaining
basis sensitivity, not a precision-qualified correction or a final molecular
rate. See `results/s0_basis_abschange_2k_seed831733.json` and
`results/s0_basis_abschange_2k_seed831737.json`, summarized in the consolidated
verification report.

For a paired comparison of the final active *spaces*, the general
`MarginalSpectatorObservable` sums S0 mode 19 harmonically in the smaller
reference model. Its remaining spectator axes then match the four-mode S0
model exactly. The exact inner sum retains the reference domain; its explicit
small-domain enumeration control has zero error. No extra inner random
sampling or conditional normalization is introduced. The sampled harmonic
replica estimates agree with the larger active-space reference to roundoff.
The physical anharmonic-space change at the **still unconverged 34k basis** is
`-48,356 +/- 4,995 s-1`, or `-23.31% +/- 3.18%`. It must not be presented as
the final effect of adding S0 19. Its report is
`results/t1_local_s0_marginal_reference_1k_seed831711.json` together with
`results/t1_local_s0_add19_E34k_1k_seed831711.json`.

The joint S0 19/20/22/23 and T1 10/19/20/23 calculation also completes.
Relative to the same four-mode S0 model with the old three-mode T1 state,
adding T1 20 changes the paired 1k estimate by
`-3,005 +/- 1,452 s-1` (`-1.89% +/- 0.90%`). This is a finite-basis interaction
control; separate active-space effects are not assumed additive. The joint
case is saved in `results/t1_local_s0_add19_t1_add20_E34k_1k_seed831711.json`.

The current verification therefore closes the spectator-domain question but
does **not** establish active-space convergence. The immediate priority is a
larger final four-mode variational basis, followed by the joint-space control
on that converged basis, further ranked-mode extensions, and final production
on the chosen model. The earlier `197,092.85 s-1` result remains a statistically
qualified result only for its original finite active model.

### Extended S0 basis campaign on Oracle (2026-10-22)

The remaining basis dependence is being checked at harmonic energy bounds
38,000 and 42,000 cm-1 (19,743 and 28,622 HO functions). Both jobs keep the
same transported four-mode polynomial, shell bound 40 and 6,000 eigenlevels.
Each isolated worker has a 128 GiB virtual-memory limit and eight BLAS workers.
The portable field, source archive checksum, job directory and completion
records are tracked in `results/s0_basis_oracle_20261022_campaign.json`.

The reusable command `scripts/solve_quartic_variational.py` accepts a modal
field NPZ and calls the general TRINITY solver. It writes a fingerprinted
state file exclusively, retains the solver residuals and boundary diagnostics,
and reports the completed output checksum. Existing remote checkouts are not
modified. The benchmark workflow `run_extended_s0_basis_controls.py` retrieves
only completed states, verifies their checksums, and compares 34k/38k followed
by 38k/42k with the general SENTINEL signed-difference estimator.

Each pair uses a new 1,024-draw pilot, then two independent 2,048-draw production
streams. An earlier pair's absolute-change proposal may initialize a new pilot
through the explicit `--transfer-proposal` switch; this transfers only a
normalized proposal, not samples or physical observables. The final active
field fingerprint and retained level/shell controls must agree. No convergence
claim follows merely from completion of these calculations.

### Sparse-method replacement of the dense extension campaign

The 42k dense calculation and the waiting production workflow were stopped
when the strategy changed. No rate is inferred from that interrupted job.
The already-running 38k reference completed in 683.24 s with maximum eigenpair
residual `1.25e-10 cm-1`; its saved-state download checksum was verified. The
campaign manifest records the interruption and completed reference.

General sparse APIs now live in `matrix_trinity.vibronic_sparse`. They retain
the same complete finite HO field and compute a positive square-root Gaussian
spectral filter, without diagonalizing the final Hamiltonian. In the current
Gaussian/Duschinsky model, an analytic initial-strength sum limits the **total
polynomial-filter** rate error to 1 s-1. This excludes sampling, finite-basis,
active-space, potential, threshold and floating-point errors.

Actual-field qualification reports:

- `s0_sparse_filter_E30k_qualification.json`: 8,296 functions, sparse matrix
  18.51 MB versus 550.59 MB for a real dense matrix; three full FC wavepackets
  agree with the 6,000-level reference within `6.49e-7 s-1`. Complete 210-state
  field controls and complex wavepackets are also checked.
- `s0_sparse_filter_E38k_qualification.json`: 19,743 functions, 49.14 MB versus
  3,118.29 MB; vacuum-spectator contribution agrees within `1.58e-8 s-1`.
- `sparse_filter_fused_complex_controls.json`: the compiled recurrence also
  matches complex Hermitian reference matrices and complex wavepackets.
- `s0_sparse_filter_batch_qualification.json`: the first SciPy batch was slower
  than independent filters; its result is retained, not presented as a speedup.
- `s0_sparse_filter_batch_fused_qualification.json`: compiled recurrence with
  four workers evaluates the three distinct configurations in 8.50 s, versus
  25.72 s for the original individual filters (observed wall-time ratio 3.03).
  It preserves the dense-reference agreement and restores a duplicate input
  row exactly. No final eigensystem is loaded by this benchmark.

Lanczos is not selected for production. Two configurations agree with their
references, but the third does not satisfy two stable checkpoints before the
8,192-step cap. Both bounded attempts are recorded in
`s0_sparse_lanczos_{4096,8192}_attempt.json`; no completed three-case Lanczos
qualification or molecular rate is claimed.

A first 42k sparse vacuum-spectator probe is saved in
`s0_sparse_filter_E42k_vacuum_probe.json`. It builds the larger Hamiltonian
without any final eigenstates and evaluates that contribution in 16.94 s.
Its reference is the **different 38k basis**: their difference is a basis
sensitivity probe, not an error against an identical Hamiltonian, and the
report explicitly marks this distinction. It cannot establish convergence of
the full sampled rate. Further basis checks should use the sparse tools with
bounded work and representative configurations before extending production.

### Sampling cost reduction: packed recurrence and scaled enclosure

The general sparse filter now reuses CSR entries across four scalar
accumulators, with explicit two/three-column remainder paths. This preserves
the original accumulation order in each column without fast-math or padded
wavepackets. A positive diagonal similarity tightens the Gershgorin enclosure;
each trial weight vector supplies a bound independently of power-iteration
convergence. The resulting interval is cached on the immutable Hamiltonian.
Force constants, HO rows, Gaussian width and the filter error budget are unchanged.

`benchmark_sparse_sampling_speed.py` retains the former recurrence as a
benchmark-only baseline. Both versions use four threads, identical physical
wavepackets, empty observable caches, and warmed compilation signatures. On
the actual 42k Hamiltonian (28,622 functions), four distinct complete Golden
Rule contributions take **66.14 s before / 19.68 s after**, an observed wall-time
ratio of **3.36**. Including the one-time 1.25 s enclosure preparation gives
**3.16**. The polynomial degree falls from 11,690 to 10,413; the maximum
contribution difference is `3.60e-10 s-1`. The report also records kernel timing
for 1–9 columns: one-column cost is essentially unchanged; batching supplies
the main gain. These are bounded performance measurements, not a completed
production-rate or basis-convergence qualification.

Reports and reproduction:

```sh
python benchmarks/sati_4pyrone_composite/benchmark_sparse_sampling_speed.py \
  --energy-bound 42000 --output /tmp/s0_sparse_sampling_speed_E42k.json
python benchmarks/sati_4pyrone_composite/benchmark_sparse_sampling_speed.py \
  --energy-bound 30000 --output /tmp/s0_sparse_sampling_speed_E30k.json
```

The saved reports are `results/s0_sparse_sampling_speed_E42k.json` and
`results/s0_sparse_sampling_speed_E30k.json`. The 30k case additionally checks
saved dense FC references and small complex Hermitian systems. The production
sampling driver already uses the optimized general implementation. Previously
cached scalar contributions remain reusable with their original error bounds.
`results/s0_sparse_filter_batch_padded4_prototype_qualification.json` records an
intermediate padded-column prototype; production uses explicit remainders with
no padded work.

### Execution host: Oracle only

Heavy numerical calculations for this campaign must run on Oracle, never on
the laptop. The paired sparse driver now defaults to `--required-hostname
oracle` and rejects a different host before constructing Hamiltonians or
running sampling. Local activity is limited to editing, file transfer and
lightweight inspection of saved results. Each remote worker has a 128 GiB
address-space limit.

The local 128-proposal continuation (seed 852751) was explicitly stopped on
request. Its partial scalar cache was backed up transactionally; no partial
rate was inferred. The Oracle continuation uses the original immutable
63-state support, original proposal and original seed. Cache rows acquired
while that series was running do not become new deterministic support.
The transfer manifest and stop record are saved in `results/`.

### Oracle continuation and manuscript snapshot (2026-10-23)

The fixed 128-proposal stream completed on Oracle with the original model
keys, proposal, seed 852751 and frozen 63-state support. Three failed transfer
attempts produced no rate and are excluded. Portable Gaussian parameters,
initial-state data and harmonic diagonal energies preserve the original
floating-point definitions across architectures; the general constructors
validate these supplied definitions against recomputation within arithmetic
roundoff. The quartic couplings and physical potential are unchanged.

`results/s0_sparse_basis_E38k_E42k_residual128_summary.json` gives the paired
38k -> 42k change **-101.22 +/- 145.61 s-1**. The residual absolute-change ESS
is 8.89, with a largest weight of 22.93%; rare-event coverage is unqualified.
Its absolute 42k rate, **44014.54 +/- 10063.90 s-1**, differs from the previous
64-proposal estimate 109990.34 +/- 30859.97 s-1. The small paired basis change
must not be interpreted as convergence of the absolute rate. The manuscript
snapshot and figure now use the completed 128-proposal estimate and explain
this instability.

Remote job root: `/home/enzo/matrix_jobs/sati_sparse_sampling_20261023`.
`campaign_status.json` tracks the completed basis stream and the 16-proposal
T1-mode-20 pilot on S0 E42k. `followup_status.json` tracks a bounded sequential
continuation: 256 independent proposals for T1 mode 20, then 256 for the S0
basis comparison with a rate-targeted proposal learned from the preceding
completed stream. Each production stage freezes its training support before
its new independent draws. The two stages use seeds 853031 and 852771,
respectively; neither is pooled with its training stream. Each stage has a
3600 s sampling budget, 4 workers and a 128 GiB address-space limit. An
incomplete stage preserves scalar cache entries but produces no rate. The
follow-up stops if its prerequisite fails. These jobs do not yet qualify
additional omitted modes or the full molecular rate.

At 00:57 CEST on 23 October, initial256 was still running normally after
about 30 minutes, with 12 complete paired batches of 32 planned batches.
Observed paired-batch cost is about 140 s, so the original 3600 s cap may
expire before completion. A single bounded Oracle timeout recovery is
prepared in `watch_followup_timeout.py` at the same remote job root. It waits
for the original wrapper, acts only on an incomplete initial256 TimeoutError,
archives that failure, and repeats the exact seed/proposal/frozen-support
design using cached scalar values. The repeat uses `--known-support`, never
refreezes training support from partial production, and has a 7200 s budget.
No partial statistical estimate is pooled. It then runs the planned summary
and basis comparison with the larger budget. Inspect
`timeout_recovery_status.json` and `followup_resume_status.json` as well as
the original followup status. There is only one recovery attempt; other
failures stop it for inspection. No extra numerical job runs concurrently
with the original campaign.

### Prepared spectral acceleration (2026-10-23; supersedes timeout recovery)

On the user's request to make the whole calculation much faster, the slow
initial256 worker was suspended with its transactional scalar cache intact.
The timeout watchdog was explicitly disabled. The authoritative continuation
is now `fast_campaign_status.json` in the same Oracle job directory;
`acceleration_pause.json` records the pause. The original worker is stopped
and replayed only after the accelerated E42k backend passes qualification.
No partial rate is inferred or pooled.

The general TRINITY module `vibronic_spectral_cache` acquires complete-lowest
energy windows once and contracts only eigenvectors close to each target.
A Hamiltonian fingerprint, all eigenpair residuals and full Gram-matrix
qualification bind the preparation to the unchanged finite matrix. Gaussian
tails have a per-strength analytic error bound; targets outside coverage use
the original positive Chebyshev filter. The same uniform observable tolerance
makes existing scalar cache entries and frozen support reusable, without
relabeling model identities or weakening their checks. The Gaussian map,
force field, initial state, HO basis, sampling law and seeds are unchanged.

Oracle measurement on four distinct acquired E38k configurations, four
workers and empty observable/component caches:

- positive Chebyshev: **21.0648 s**;
- prepared spectral window: **0.91754 s**;
- observed batch speed ratio: **22.96**;
- maximum absolute contribution difference: **1.642e-8 s-1**;
- recurrence compilation is excluded from both timings;
- the E42k acquisition was paused during measurement to avoid competing load.

Evidence: `results/s0_prepared_spectral_speed_E38k_warm.json`. These are
per-batch timings, excluding one-time acquisition. The existing E38k solve
originally cost 683.24 s; its spectrum was requalified and saved for reuse in
37.78 s. E42k is acquired once on Oracle using 16 workers with a 128 GiB
address-space limit; its acquisition cost and speedup remain to be measured.
Only the small E38k metadata/report were downloaded, not the large spectral
arrays. The generic preparation command is `scripts/prepare_gaussian_spectrum.py`;
large arrays stay on Oracle and support read-only memory mapping.

The bounded fast campaign waits for E42k preparation, compares both the
three- and four-mode T1 cases against the previous filter/cache, and requires
numerical agreement plus a measured speed ratio of at least 2 before using it.
It then replays the original fixed 256-proposal initial-space design from the
same frozen 17-state support, followed by the planned independent 256-proposal
basis comparison with both prepared spectra. New reports explicitly record
that a final eigensystem was loaded and identify the preparation metadata.
`followup_status.json` is marked as superseded when the actual replacement
occurs. No full molecular or active-space convergence is claimed by these
performance measurements.

### Faster spectral acquisition and completed fast streams (2026-10-23)

The generic preparation tool now supports native MKL dense windows and sparse
inertia-guided windows. No new Python dependency or machine-specific path is
embedded in the TRINITY algorithms; the native library is supplied explicitly.
The C API uses the documented uppercase MKL service entry points and LP64
indices. Successful qualification evidence excludes the initial ABI probe
that exited without producing any numerical result.

On the 8,296-function E30k field, the same 4,760 eigenpairs were obtained with
eight workers in 131.7326 s using SciPy/OpenBLAS and 34.5535 s using native
MKL: **3.8124 times faster in the diagonalization phase**, with maximum energy
difference 2.24e-10 cm-1. This comparison excludes matrix construction and
subsequent full-spectrum qualification. Inertia and shifted inverse actions
were checked against the complete low-energy reference. Reusing the symbolic
analysis reduced a subsequent E30k factorization from 1.246 s to 0.623 s;
counts and inverse residuals were retained. Small full-spectrum sliced runs
also passed every residual and the full orthogonality check.

The full E42k sparse acquisition recovered **all 4,852 required eigenpairs**
in 54 energy windows. Its unperturbed inertia count equals the dense count.
Against the previously completed, identical 28,622-function dense Hamiltonian:
maximum energy difference **2.15e-10 cm-1**, minimum same-root fidelity
**0.9999999999999976**, maximum sliced residual **1.13e-8 cm-1**, full Gram
error **1.96e-11**. See
`results/s0_sliced_preparation_qualification_E42k.json`. No coupling was pruned.

The sparse campaign retained its counts and 18 completed windows when resumed
with symbolic reuse and 16 independent processes (32 total native workers).
Its recorded 261.43 s is a **checkpoint resume**, not a fresh acquisition.
The complete sliced workflow, including its first attempt and restart, took
706.27 s. The dense 1,314.17 s wall measurement includes deliberate pauses
for separate benchmarks. Do not infer a cold solver speed ratio from these
mixed measurements; the controlled 3.81x comparison above is the measured
preparation-phase speedup. Both complete spectra remain on Oracle.

The full E42k contraction benchmark passed for both initial states:
35.0351 -> 0.98475 s (35.58x, three-mode T1), and
34.9158 -> 1.12789 s (30.96x, four-mode T1). The initial fast controller's
process-identity guard correctly refused a lexical /home versus resolved
/local/scratch alias; canonical path comparison fixed that guard without
relaxing process command checks. Both fixed 256-proposal streams then completed.

- Initial-space stream: reference 137271.69 +/- 25010.70 s-1;
  adding T1 20 gives 132570.47 +/- 24506.05 s-1;
  paired change -4701.22 +/- 1654.83 s-1.
- Rate-targeted basis stream: E42k rate 159727.68 +/- 38717.62 s-1;
  E38k -> E42k change -294.33 +/- 33.47 s-1.

These rates are still statistically preliminary. In particular, small basis
changes do not establish rare-event coverage, active-space or molecular
convergence. `precision_campaign_status.json` now tracks two fixed independent
1,024-proposal streams with the qualified sliced spectrum. They use seeds
853051 and 853057, a shared frozen support acquired before either stream,
and the same proposal trained only on earlier completed streams. New cache
values are reusable by the second stream but never added to its deterministic
support. The 2,048-proposal summary excludes all training and incomplete runs.
Each worker runs on Oracle with four sampling workers, a 128 GiB address-space
limit and an 1,800 s sampling budget. Large spectral arrays were not downloaded
to the laptop. Full active-space and molecular convergence remain unqualified.

## Final finite-model controls (23 October 2026)

Both independent 1024-proposal streams completed;
`t1_sparse_add20_S0E42k_residual2048_summary.json` gives the S0 four-mode
reference 160567.63 +/- 18301.02 s-1 and the four/four-mode rate
154949.85 +/- 16785.55 s-1. The paired T1 mode-20 change is
-5617.78 +/- 1808.34 s-1. This is 11% sampling precision, not all-mode
convergence. Pilot streams are not pooled into this summary.

`run_sparse_paired_basis_importance.py` now accepts separately qualified
`--reference-initial-state`, `--reference-initial-modes`,
`--reference-initial-qualification`, and `--reference-initial-projection-cutoff`
inputs. This permits direct HO8/HO12 comparison of the same local four-mode
state without substituting the earlier three-mode reference. Every state is
checked against its qualification hash and the exact physical model cache key.
`run_final_projection_control.py` declares the fixed 256-proposal Oracle run,
seed 854011, with a 128 GiB limit and unchanged S0 Hamiltonian. Its proposals
are independent of the frozen pilot, and this sensitivity stream is not pooled
with the physical active-mode comparison.

`audit_current_spectator_domain.py` applies the general Gaussian number-moment
engine to the actual HO8 four/four-mode model. The omitted-domain bound is
2.1602 s-1 (occupation 0.30745, energy 1.85273), using the stored Gershgorin
spectral enclosure, not an assumed zero active ground energy. Floating-point
rounding is not enclosed by interval arithmetic.

`audit_current_active_scope.py` uses the general polynomial audit on all
available transported in-plane derivatives. Mixed terms involving omitted
modes remain nonzero. Its coefficient norms are descriptive only; they do
not supply a small omitted-rate bound. No all-mode convergence claim follows
from the finite oscillator-basis or spectator-domain controls.

The direct HO8 -> HO12 control completed in 326.86 s: change
+50.00813 +/- 273.41545 s-1, 256 paired proposals. The reference physical key
is identical to the expanded model in the independent 2048-proposal
production; states, domain and moment normalization have been cross-checked.
`current_finite_model_completion.json` records completed controls, source and
implementation hashes and unresolved scientific limits. It explicitly leaves
full molecular/active-space convergence unqualified.

## All-mode convergence work (supersedes finite-model closure as the objective)

The requested order is all 19 in-plane modes, then the seven T1 B3LYP-positive
out-of-plane coordinates, then a separate one-dimensional treatment of the
B3LYP-imaginary coordinate. `prepare_all_mode_convergence.py` acquires the
full available in-plane fields and prerequisite/cost audits for every
one-mode extension. `qualify_all_planar_prerequisites.py` independently checks
the negative quartic rays against the original printed source coefficients
and records the signed-mode correspondence. These are prerequisites, not
completed all-mode rate convergence. All numerical work runs on Oracle with
a 128 GiB address-space limit.

Both full planar polynomials have an explicitly verified unbounded direction.
For S0 the leading coefficient on the saved ray is -11.46238 cm-1; its
positive-radius polynomial barrier is 16922.36 cm-1 above the expansion origin.
This is not a physical dissociation barrier. A global ground-state solver for
that unmodified polynomial cannot supply the intended convergence limit.
A local-domain or physically extended potential must be qualified as the
active space grows. T1 already uses an explicit local-domain definition.
The full S0 oscillator space below 42k cm-1, with a 40-quantum cap, contains
at least 10^12 states; full enumeration is not a viable extension strategy.

T1 B3LYP mode 1 is -218.338308 cm-1 and fully out of plane. Its main revDSD
partner is mode 4 at +439.455795 cm-1, with squared overlap 0.7359007163.
Other components are revDSD 9 (0.1590564521) and 13 (0.1050408169). Thus the
seven-plus-one split must respect the actual collective coordinate: deleting
one revDSD mode would not freeze exactly the B3LYP-imaginary direction.
This harmonic issue is distinct from global quartic confinement.

## Procedure actually used, and continuation without electronic recalculation

The 23 October clarification keeps the existing geometries, electronic jobs
and computational procedure. No new GDV/B3LYP derivatives along revDSD modes
were submitted. Two calculations must be distinguished:

1. The frequency-corrected harmonic proxy uses B3LYP potential-only VPT2/GVPT2
   shifts computed in the original B3LYP normal coordinates, with B3LYP
   harmonic denominators. Those shifts are added to revDSD harmonic
   frequencies after mass-weighted Cartesian mode matching. This path is
   not a fresh VPT2 calculation with revDSD denominators.
2. The finite variational FGR calculation uses revDSD quadratic frequencies
   and the B3LYP cubic/quartic polynomial transported into the revDSD modal
   frame. For dimensionless coordinates the map is
   A_ij = sqrt(w_B3_i/w_rev_j) (L_B3_i dot L_rev_j), after mass-weighted
   Eckart alignment. F3/F4 are contracted with A on every index, with no new
   semidiagonal truncation after transport. These tensors come from the
   existing B3LYP geometries; this is tangent transport, not new derivatives
   at revDSD geometries or a Taylor translation. The resulting H0 uses
   revDSD frequencies. The FGR solver is variational, not an insertion of
   precomputed B3LYP frequency corrections into that Hamiltonian.

Both paths declare the printed semidiagonal-source model with unprinted
coefficients zero. The t1_composite_frequencies.json and
s0_variational_composite_frequencies.json files document the first path;
run_variational_overlaps.py and the sparse production document the second.
The FGR calculations retain the Cartesian intersurface Duschinsky map, the
qualified local T1 definition and explicitly finite active spaces.

The continuation uses the same existing source QFFs. T1 source modes
2/3/6/7/8/11/12 are the seven positive B3LYP out-of-plane modes; source
mode 1 and every F3/F4 monomial containing it remain excluded. All 27
revDSD harmonic modes remain present. The excluded B3LYP direction is a
collective direction in revDSD coordinates, not simply deletion of revDSD
mode 4. S0 has no negative B3LYP harmonic mode.

General support now resides in `matrix_trinity.vibronic_gaussian_fields`:
`gaussian_normal_quartic_field` builds a selected positive source polynomial;
`gaussian_field_in_harmonic_frame` transports it into an explicit target
frame; `normal_field_as_sonic` supplies the same potential-only GVPT2 input
used by the earlier proxy. The rank-deficient anharmonic map is allowed only
explicitly and leaves the target harmonic quadratic model intact. The
original planar protocol remains the default of existing callers.
`extend_positive_out_of_plane.py` runs the extension on Oracle with 128 GiB
and four numerical workers; its initial control checks that the general
transport reproduces the existing planar tensors. New files have distinct
names; earlier fields and rates remain preserved. Extension preparation or
proxy convergence does not qualify an all-mode variational FGR rate.

## Verification requested for the B3LYP-imaginary OOP coordinate

`check_negative_b3_composite_mode.py` uses the existing GDV log and checkpoints,
with no new electronic calculations. `read_gaussian_saddle_qff` resolves
Gaussian's imaginary normalization against both printed real physical
derivative columns. One reduced quartic coefficient is printed as asterisks;
its real value is reconstructed only with explicit permission and only from
the common rounding interval of the two physical columns. The interval and
the source token are retained. The maximum induced VPT2 fundamental rounding
uncertainty from that one coefficient is 5.25e-5 cm-1.

The composite H0 is revDSD; all 27 real B3LYP source F3/F4 coordinates are
transported, including monomials containing source mode 1. The numerical
tensor contains the complete declared polynomial after transport, while
unprinted and four-distinct *source* coefficients remain zero.

- Principal revDSD mode 4: harmonic 439.455795 cm-1, coupled ordinary VPT2
  fundamental 1149.04479 cm-1.
- A frozen-transverse 1D calculation along the projected original B3LYP
  imaginary physical direction has composite harmonic frequency
  564.72934 cm-1 and variational gap 1822.38013147 cm-1. These are collective
  1D values, not the all-mode fundamental of revDSD mode 4.
- `negative_b3_mode_1d_refinement.json` compares HO cutoffs 96/128/192; the
  final gap change is 3.40e-8 cm-1, and its boundary probabilities are negligible.
  The largest eigenpair residual at cutoff 192 is 9.2e-8 cm-1. Polynomial
  transport checked on independent coordinate points differs by <1e-14 cm-1.
- The 1D derivative is strongly quartic (F4=79268.84 cm-1); a positive result
  is not evidence for a small perturbative correction or complete coupled
  convergence. Coupled GVPT2 calculations at total quanta 2 and 3 are recorded
  separately. Any negative or unstable other fundamentals remain reported;
  no all-mode FGR qualification is inferred.

`t1_all_source_real_full_rev_field.npz` on Oracle is the new inclusive input,
separate from the previous source-mode-excluded field. The existing FGR rates
are not relabelled as results for this inclusive model. The refinement
report includes an exact immutable snapshot of its input report for provenance.

### Remaining-mode assignments and inclusion controls

`include_remaining_modes.py` runs on Oracle with a 128 GiB address-space limit
and four BLAS threads. It uses the saved full S0 positive-source field and the
signed, inclusive T1 field; it acquires no new electronic derivatives. It solves
all 54 frozen-transverse one-mode potentials in shells 48/96/192 and writes all
46 core-plus-one fields with every retained mixed term. `audit_one_mode_blocks.py`
distinguishes full-polynomial coupling scores from actual core-plus-one scores,
checks negative rays by independent canonical monomial summation, and compares
the inclusive and positive-source-only T1 out-of-plane blocks. These scores are
not rate-error bounds; 1D convergence is not coupled-state convergence.

`probe_s0_mode_inclusion.py --mode 15` (or `--mode 21`) compares the original
anharmonic core plus a harmonic fifth oscillator against the five-mode coupled
field in exactly the same energy- and shell-bounded basis. Three fixed spectator
configurations are evaluated with the bounded Gaussian sparse filter, the
previously qualified four-mode T1 local state and its HO8 projection. The results
are conditional FGR contributions, not a sampled molecular rate. No old cache,
production result, or spectator-domain bound is reused as a certificate for the
new active space. New fields and controls are stored separately.

### Native ARCHITECT/ZAFF continuation (existing general implementation)

The full coupled quartic has failed the enlarged T1 local-box controls. The
native representation already exists and must be reused rather than duplicated:

- `matrix_chem.native_reference.native_reference_from_derivatives` matches
  orders 0--4 with inverse-distance switched stretches, cosine valence angles
  and chemically typed periodic torsions.
- `matrix_architect.native_reference.compile_native_reference_parameter` emits
  the existing ZAFF records from those local derivatives.
- `matrix_architect.asymptotic_pic` evaluates native mixed products and applies
  the switches of every defining covalent bond. Its general correction factors
  include `sin`, `one_minus_cos`, `jet_sin` and `jet_cos`.
- `matrix_architect.esalci_reconstruction.reconstruct_native_from_esalci_hessians`
  preserves the complete reference E/G/H, fits the observed third/fourth-order
  response with rank control, and can use independent residual E/G observations.
  Missing four-distinct-index derivatives are not interpreted as measured zeros.
- `reconstructed_zaff_evaluator` exposes the full frozen native PES and analytic
  derivatives. This is the boundary to use in a direct variational evaluator.

Integration TODO: provide a direct-PES variational consumer of that evaluator,
with explicit state-specific ZAFF2 (revDSD quadratic reference) and ZAFF3
(B3LYP anharmonic refinement) provenance. The existing
`build_normal_mode_anharmonic_field_from_architect` produces another QFF; using
that polynomial again would not retain the native global functional form.
A central local match does not certify global topology or high-energy rates.
The newly authorized GDV points should validate/refine this same native model,
not define a second molecule-specific cosine potential. No GDV scan has yet been
submitted while this handoff and its coordinate/state requirements are resolved.

`sample_s0_mode_inclusion.py` supplies the first finite-domain paired residual
pilots for S0 modes 15 and 21. Their sixteen proposals are independent of the
proposal-training calculation, with the three deterministic conditional probes
frozen before production draws. ESS and maximum-weight diagnostics are reported;
these runs do not establish sampling or basis convergence.
`qualify_out_of_plane_locality.py --wide` additionally qualifies reduced
three-mode {OOP,19,23} subspaces for modes 1,2,6,8,12. This is not qualification
of their full five-mode initial-state additions.

### Native composite ZAFF construction (23 October 2026)

`prepare_native_zaff.py` constructs separate S0/T1 native PIC references on
Oracle with a 128 GiB address-space limit. ORACLE perceives the existing revDSD
geometries. Its rigid reorientation is applied to the Hessian; atoms and internal
geometry are preserved. ARCHITECT's Morse/cosine/Fourier bonded terms and the
complete frozen Gaussian-electrostatic/Exp-PE terms are retained. An independently
checked native linear/quadratic correction restores zero reference force and the
full 27-dimensional revDSD vibrational Hessian. The negligible nonstationary rigid
component of the raw Cartesian Hessian is explicitly removed and reported, rather
than forcing it into a translationally/rotationally invariant molecular PES. The
initial typed PIC reference alone failed stationarity and is not accepted.

`fit_native_zaff.py` fits **only observed** B3LYP cubic/quartic derivatives to
native corrections with zero E/G/H at reference. Source derivatives remain at
the original B3LYP geometry and are tangent-transported into the stationary
reference, as in the preceding composite approximation. T1 uses the previously
verified real signed-mode convention, including the B3LYP-negative direction;
its quadratic curvature is supplied by revDSD. Missing printed entries are not
zero observations. No off-reference polynomial energies are treated as QM data.
All support-bond switches are retained in the actual evaluated potential.

The connected three-primitive catalog fitted all 1000 S0 cubic observations but
failed the quartic gate (maximum residual 17.19 cm-1). `--quartic-completion`
therefore adds the full fourth-order product space of a rank-certified independent
native coordinate view, including four distinct primitive supports. It adds no
unmeasured modal derivatives. The failed result remains archived separately.

Oracle commands, in the campaign source root:

```sh
python benchmarks/sati_4pyrone_composite/acquire_zaff_cm5.py
python benchmarks/sati_4pyrone_composite/prepare_native_zaff.py \
  --population-directory native_zaff_4pyrone_20261023/cm5-pbe0-def2svp \
  --output-root native_zaff_4pyrone_cm5_20261023
python benchmarks/sati_4pyrone_composite/fit_native_zaff.py \
  --directory native_zaff_4pyrone_20261023 --state S0 --quartic-completion
python benchmarks/sati_4pyrone_composite/fit_native_zaff.py \
  --directory native_zaff_4pyrone_20261023 --state T1 --quartic-completion
python benchmarks/sati_4pyrone_composite/qualify_native_zaff_derivatives.py
```

The general implementation is in `matrix_architect.native_pic_field` and
`matrix_architect.native_modal_derivatives`; benchmark scripts only select the
existing molecular data and write provenance. Portable native JSON artifacts
can be loaded with `load_native_pic_field`, which provides direct `energy`,
`energies` (batch), and analytic E/G/H callbacks. The artifact retains native
functions; it does not serialize a reconstructed modal quartic. An explicit
`physical_field_qualified=false` remains until independent GDV off-reference
points and domain controls have passed. A local derivative fit alone does not
qualify a global potential, the enlarged initial local state, or the rate.

### CM5 protocol correction and stopped exploratory fits

The exploratory `native_zaff_4pyrone_20261023` fields used ORACLE
**electronegativity estimates**, despite retaining Gaussian electrostatics and
Exp-PE. They do not meet the KEYMAKER population policy and are superseded;
the active joint fit was stopped on the user's instruction. Their fit and
pruning results are diagnostic history, not production fields. In particular,
S0 passed joint calibration but failed the new independent mixed-mode points
(energy errors -373.69 and +346.98 cm-1). It is not a validated potential.

The installed `architect-zaff-hierarchy.v5` requires PBE0/def2-SVP on the
**declared reference geometry**, complete atom-mapped CM5 charges and Mayer
bond orders. `acquire_zaff_cm5.py` runs fixed-geometry GDV single points on
Oracle (128 GB each), seeded from the corresponding revDSD checkpoint, and
calls the owner of `apoc-electronic-analysis.v1`, `matrix_apoc.service.analyze_source`.
The APOC computation consumes the electronic density and AO basis without
another geometry optimization. Both S0/T1 analyses passed whole-vector charge,
electron and spin checks; total CM5 charges were 5.55e-17 e for each neutral.

`prepare_native_zaff.py` now requires an explicit population directory and a
separate output root. It attaches the complete APOC population before ARCHITECT
construction, checks that CM5 and Mayer were actually consumed, and refuses
an estimated-charge fallback. The native bonded reference must be refitted
with the CM5 nonbonded contribution subtracted exactly once; swapping charge
vectors in an already fitted field is not a consistent replacement.
Geometries, revDSD harmonic tensors and existing B3LYP observations are retained.

The T1 population-state continuity check compares occupied alpha/beta subspaces
across the two AO bases using the explicit cross-AO overlap. Occupied counts
remain 26/24; minimum singular overlaps are 0.995560/0.993846, with mean squared
overlaps 0.998571/0.998093. This supports the intended electronic occupation
rather than relying on multiplicity alone. Compact population and overlap
reports are in `results/native_zaff_cm5_20261023/`.

### Joint anharmonic fit resumed with CM5

Both CM5 parent fields were rebuilt successfully. Their anchored native E/G/H
retain the revDSD vibrational Hessian (maximum Hessian changes 4.385e-10 and
3.854e-10 Eh/bohr² for S0/T1). The initial typed fit remains a diagnostic stage;
its REVIEW status is not a physical qualification of the final PES.

The current runner prepares molecule-specific observations and calls the
registered general `zaff4-native-coupling-fit.v2` owner. It requires the CM5
parent provenance and identical old/new reference frames. Outputs are separate
from the superseded electronegativity-charge campaign.

```sh
python benchmarks/sati_4pyrone_composite/fit_native_nonlocal_zaff4.py --state S0 --workers 16
python benchmarks/sati_4pyrone_composite/fit_native_nonlocal_zaff4.py --state T1 --workers 16
```

Defaults select `native_zaff_4pyrone_cm5_20261023` for fields and the original
campaign solely for measured QM data. S0 uses 1000 cubic, 2797 quartic and four
nonlocal E/G/H points; T1 uses 1004 cubic, 2911 quartic and twelve nonlocal
E/G/H points. The two S0 mixed points and six T1 intermediate points remain
excluded from calibration. The Oracle run scripts execute their independent
comparison after each successful joint fit. A completed fit is not an independent
validation pass. Each numerical fit has a 128 GiB address-space limit.

### Current procedure: internal fit and protected completion (23 October 2026)

This procedure supersedes the joint local/nonlocal calibration described above.
The previous numerical campaigns remain historical diagnostics. They are not
inputs to the new fit, and no additional external electronic points are required.

1. Declare the initial cubic/quartic bonded field in internal coordinates.
   Missing internal derivatives are zero by a model closure. Four-distinct
   internal quartics are zero; no independent parameters are fitted for them.
2. Match that internal field with ZAFF native inverse-distance and trigonometric
   functions, including the cubic functions' contribution to fourth derivatives.
   Preserve the parent harmonic field and frozen CM5 nonbonded contribution.
3. Apply asymptotic completion. Every added term must vanish through fourth
   order at the reference. Optional external information may determine angular
   boundaries or dihedral periodicity only, without refitting the local field.
4. Search the completed native field for candidate spurious minima. Declare the
   search domain, initial geometries and known physical basins explicitly.
   Regularize only when such minima are found, using sixth-order native terms
   that preserve the same local four-jet and any supplied angular/periodic
   conditions. Boundary hits, saddles and failed optimizations remain unresolved.
5. Transform to internal normal modes only after the finite minima gate passes.
   Keep induced four-distinct modal quartics. The bonded modal contribution is
   labelled separately from frozen nonbonded; it is not a total molecular QFF.

The general owner is `matrix_architect.native_local_completion`, registered as
`zaff4-internal-asymptotic.v1`. The existing joint fit remains an explicit
historical operation; the new route does not call it.

```sh
keymaker --zaff4-internal-fit REQUEST.json
# Owner command, for the same portable request:
architect zaff4-internal REQUEST.json
```

Request schema: `matrix.architect.zaff4_internal_request.v1`. Required fields:
`required_host`, `memory_gib` (128), `parent_field`, `internal_derivatives`,
`minima_search`, `strengths_hartree` and `output_directory`. The strength sequence
starts at zero and is explicitly supplied. Optional fields: `workers`,
`asymptotic_corrections`, `normal_coordinate_jets`, `search_options`.

`internal_derivatives` is an NPZ archive containing `reference_angstrom`,
`target_indices_3`, `target_values_3_hartree`, `target_indices_4`,
`target_values_4_hartree`. Indices
are zero-based primitive indices; values are derivatives, not Taylor coefficients,
in hartree/angstrom/radian units. The complete bonded parent baseline through
fourth order is extracted from its actual native functions in the identical
primitive gauge, including every support-bond switch. Metadata is
`matrix.architect.internal_bonded_derivatives.v1`, with the exact `parent_sha256`,
`derivative_scope="bonded_internal"`,
`missing_internal_derivatives="zero_model_closure"` and `source_sha256`.
Normal-coordinate source observations cannot simply be renamed internal data.

`minima_search` contains `search_basis_angstrom` (full vibrational Cartesian
search chart, not a force-constant transformation), `seeds`, `bounds` and
`allowed_minima` in that chart. Optional `preserved_condition_geometries` protect
the declared angular/periodic conditions during regularization. This is a
field-only calculation on Oracle, with no QM backend calls or keyword changes.

Optional completion JSON uses
`matrix.architect.native_asymptotic_conditions.v1`, `condition_roles` and
`corrections` (each with `coefficient_hartree` and native `factors`). The owner
rejects any factor product with reference vanishing order below five.

Optional normal export uses the frozen bonded parent's harmonic field and
additionally requires a parent-bound coordinate archive with
`coordinate_map="linear_internal_modes"`, `reference_angstrom`, `first`, `second`
and `third` (the latter two are zero for this linear internal-normal map).

Acceptance reports concern the declared finite minima search. They do not prove
global absence of all additional basins. No molecular fit or minima result for
this new procedure is claimed by the protocol registration itself.

### Protected completion of fitted native couplings

`architect complete-couplings REQUEST.json` invokes the general owner
`matrix_architect.native_coupling_completion.run_native_coupling_completion`.
It completes an existing frozen native fit; it does not acquire electronic
points or refit its local derivatives. This runtime operation is separate from
the historical sixth-order scan in the KEYMAKER v1 request above.

The completed energy is
`V_fit + (exp(-(s/R^2)^3)-1) * DeltaV`, where `s` is a smooth squared distance
in scaled native inverse-distance, angle and periodic coordinates. `DeltaV`
contains only added native corrections starting at degree three. The switch
differs from one first at degree six, so the added energy starts at degree
nine. All derivatives through order four of the chosen fit, including negative
quartics, are preserved. No positivity constraint is imposed on the QFF.
Optionally, nonnegative even-power products remain active; their sign is a
property of the whole product, not of a modal fourth derivative.

Request schema: `matrix.architect.native_coupling_completion_request.v1`.
Required fields are `required_host`, `memory_gib` (128), `baseline_field`,
`fitted_field`, `minima_search`, `factor_scales`, decreasing positive `radii`,
and `output_directory`. Optional fields are `workers`, `search_options` and
`preserve_nonnegative_terms`. The owner checks the exact frozen parent,
including CM5 nonbonded parameters and the baseline correction prefix.
The search NPZ additionally contains `reference_angstrom`; optional
`counterexamples_angstrom` retains previously found pathological geometries.

Classification requires a measured small projected gradient, positive full
vibrational Hessian and membership of a declared physical basin. Optimizer
status is reported independently. Boundary hits, nonstationary endpoints and
unrecognized minima cannot pass. A finite search pass does not certify global
absence of minima or spectral accuracy.

Inverse preparation from modal source tables uses only supplied observations.
Missing modal entries are not zero observations: the initial zero convention
concerns internal parameters. The complete native cubic and repeated-index
quartic catalog excludes independent four-distinct internal quartics. Source
fitting and final normal-mode export remain separate steps. Native Hessians
are accumulated with fixed coefficient weights in internal space before the
Cartesian transformation, avoiding a Hessian tensor per term.

### Final local-data reconstruction for this paper

The final refinement uses joint native cubic/quartic fitting, preserving the
measured cubic response while optimizing its null space together with the
quartic coefficients. S0 uses `zaff4-local-joint-energy1/S0`; T1 uses
`zaff4-final-refinement1/T1-local` in the isolated Oracle repair campaign.
Their maximum quartic source residuals are respectively 0.629084 and
5.199152 cm^-1; RMS values are 0.051198 and 0.323476 cm^-1. These are reduced
derivative residuals, not frequency errors. Neither frequencies from the
local polynomial nor from a diagonal anharmonic model are acceptance targets.

`finalize_native_fields.py` orchestrates the remaining finite controls through
the existing ARCHITECT and TRINITY owners. It switches the entire signed
correction together, adds 16 independent mixed starts to the existing 71,
expands the Cartesian search bounds by 25%, and records direct native-PES
1D grid/box controls and selected 2D controls. The final campaign is
`zaff4-final-refinement1`, with S0 controls under `final/S0` and T1 controls
under `T1-final/T1`. Each numerical process runs on Oracle with a 128-GiB
address-space limit. No new electronic points or QM keywords are used.
Execution reports and failures must be inspected before freezing the fields;
the orchestration does not grant full molecular spectral or rate convergence.

The paper documents this reconstruction from existing local force data and
the ensuing physical completion.

### Direct-native-potential Golden Rule calculations

The general `matrix_trinity.native_pes_hamiltonian.build_native_modal_hamiltonian`
projects a complete potential callback by Gauss--Hermite quadrature into a
declared HO basis. It uses the analytic HO Hamiltonian plus the quadrature
of `V_native - V_harmonic`; this is an integration identity, not a quartic
re-expansion or a quadratic potential tail. No matrix-element pruning is
applied. Workspace, quadrature-point and basis budgets are checked before
acquiring native energies. The resulting common Hamiltonian container can
reuse spectral windows and the full Duschinsky spectator-overlap machinery.

`run_native_zaff_fgr.py` is Oracle-only benchmark orchestration. Fields must
match `zaff4-final-refinement1/paper-models/manifest.json`. It records the
active coordinates, field hashes, direct-potential quadrature, initial HO
projection norm, final energy bound, fixed electronic inputs and sampling
uncertainty. `--prepared-directory` reuses identical native Hamiltonians;
`--proposal-from` requires the same model and an independent pilot seed;
`--known-support-from` freezes a previous model's finite observable support
before sampling only its complement. None of these reuses relaxes the
Hamiltonian, coordinate-frame or field identity checks.

The first 2D pilot uses T1/S0 modes 19 and 23. The next core uses T1 modes
10/19/23 and S0 modes 20/22/23. Remaining modes are explicitly harmonic
spectators with Duschinsky mixing. The full harmonic TD rate is the control
variate, with a sampled finite-domain native-minus-harmonic correction.
These are reduced-model rates; neither all-mode convergence nor negligible
spectator-tail corrections are inferred from sampling precision alone.

### Native-potential energy-only performance (Oracle, 2026-10-24)

The general nonbonded energy API avoids building Cartesian gradients and
Hessians during native-potential quadrature. For the frozen S0/T1 fields,
32 molecular geometries and median timings over three repetitions give
full-potential speedups of 2.30/2.33 and nonbonded speedups of 4.31/4.26.
Both energy comparisons have zero maximum difference in this batch; no
field parameter changes. Evidence:
`results/zaff4_final_refinement_20261024/energy-only-benchmark.json`.
These timings describe potential acquisition, not total rate throughput.
`--prepared-spectrum` additionally reuses a fingerprint-checked eigenwindow;
with cached Hamiltonians the field evaluator is loaded only if needed.

### Matched quartic/ZAFF comparison

`compare_quartic_native_fgr.py` compares the archived transported semidiagonal
source polynomial with the frozen native functions, without refitting either.
It uses T1 modes 10/19/23 and S0 modes 20/22/23, the same Cartesian-modal
kinetic operator, full Duschinsky map, gap, SOC, broadening and spectator domain.
The T1 quartic is unbounded globally: its archived L6/grid47 local-box state
is retained after checking the source-field checksum. A checksum mismatch
requires explicit reproduction in the same box/grid/projection and agreement
within 1e-6 cm^-1 and 1e-8 squared-overlap loss; it is never silently waived.
Both initial states
are projected onto the common total-quanta-8 HO basis with norm controls.
The final HO occupation sets must match exactly; the quartic uses analytic
matrix elements, while ZAFF reuses its direct-quadrature Hamiltonian.

Outputs include signed 1D/mixed potential cuts, the first twelve S0 levels
and their squared overlaps, the initial-state squared overlap, and a paired
FGR estimate on common occupation draws. The quartic source is truncated
only before transport; no second semidiagonal truncation is introduced.
Native reconstruction residuals and its nonpolynomial continuation are both
part of the model difference. Finite cuts, low-level agreement and paired
sampling precision do not establish global PES accuracy or all-mode FGR
convergence. `plot_quartic_native_comparison.py` produces scientific figures
from saved results on Oracle.

For an independent continuation, `--paired-pilot` reuses the fingerprint-checked
quartic eigenwindow and freezes the common SQLite observable support of the
paired training run. Only its complement is then sampled through the general
SENTINEL estimator; the production seed must differ. Previously inherited
support is retained. `--cuts-from` reuses source-checked potential cuts and an
exact-checksummed reproduced local state when available.

The direct-native driver also accepts `--prepared-initial-directory`, allowing
an S0 quadrature control to reuse the unchanged T1 Hamiltonian. The current
three-mode quadrature control is 32 -> 40 points per axis; it is a numerical
control of the same frozen field, not a new fit or electronic calculation.

The 8192-proposal paired continuation gives quartic/native rates of
192216.8 +/- 7535.5 and 97889.9 +/- 5944.4 s^-1, respectively. The directly
paired difference is -94326.9 +/- 5650.6 s^-1. With 4440 frozen common
configurations and cached spectra, the run takes 217.6 s on Oracle.
Uncertainties describe sampling only: the 3D native quadrature control and
all-mode convergence remain separate. Evidence:
`results/quartic_native_comparison_20261024/paired-refined-production.json`.
`compare_native_quadratures.py` automatically waits for the fine-quadrature
job when given its PID, then uses general spectral providers and SENTINEL
common-draw sampling to compare the unchanged native potential at both orders.
It records a dependency failure if that job ends without a result.

### Frozen-field controls over the remaining modes

`run_native_all_mode_controls.py` reuses the archived 1D ZAFF potentials for
all 27 modes on each surface. It computes the lowest 16 levels at L6/n191,
L6/n383 and L8/n511, recording grid and box changes and outer probabilities.
No potential is refitted or reacquired for these 1D controls.

The general TRINITY owner `sample_connected_modal_cuts` then evaluates
V(A,b)-V(A,0)-V(0,b)+V(0,0), reusing pure cuts and duplicate geometries.
For this case, A is the existing three-mode core; b ranges over every remaining
mode. Signed axis and mixed core displacements span declared harmonic energies
(S0: 5000/15000/30000; T1: 1000/3000/6000 cm^-1). Candidate coordinates span
[-6,6] for S0 and [-3,3] for T1. The output ranks finite-cut coupling energies;
it does not discard modes or certify rate convergence. Both calculations run
only on Oracle, with 128 GiB per process and four numerical threads.

`extend_native_high_level_boxes.py` reuses all 511 archived L8 points and
acquires only the missing outer strips (256 new points plus three origin/frame
checks per mode). Nested L8/L10/L12 sine grids share spacing 1/32. All 27 modes
of each surface are solved for 16 levels. The largest L10-to-L12 level changes
are 1.23e-8 cm^-1 (S0) and 2.67e-7 cm^-1 (T1); the maximum L12 outer-strip
probabilities are 8.21e-12 and 4.58e-11. These box controls are separate from
the L6 grid-spacing control and from coupled accepting-state convergence.
`summarize_native_mode_controls.py` records mass-weighted perpendicular motion,
single-mode fundamentals, field identities, input hashes and SI tables.

### Paired FGR inclusion queue

`run_native_all_mode_queue.py` waits for successful completion of both 3D
basis-rate comparisons and the final completion marker. A missing/failed
dependency cannot release the queue. It also checks the algorithm verification
report and exact source hashes. Up to four Oracle processes run concurrently,
each limited to 128 GiB and four threads. No new electronic points or fits enter.

The first sweep checks each of the 24 remaining modes of each state separately,
in connected-cut ranking order (S0 mode 8 and T1 mode 22 first).
`run_native_mode_increment.py` uses the general TRINITY native extension owner.
It reuses the frozen 3D core and forms an explicit product with the extra mode.
For S0, native occupation caps 1 and 2 are compared, followed by the matched
harmonic/native extension at cap 2. For T1, initial-state caps 2 and 4 are
compared, followed by the original/native initial-state comparison at cap 4.
The same declared finite occupation set and common outer spectator draws are
used for each paired comparison. The core cut is retained at 50000 cm^-1 for
S0 and the existing shell-14 space for T1. This is a first inclusion sweep:
extra-mode quadrature and joint multi-mode inclusion still require controls.
Completion of 48 individual increments never asserts full-mode convergence.

The general owner integrates the extra GH coordinate first, then projects the
remaining core blocks with BLAS symmetric/rectangular rank updates. It preserves
the direct tensor quadrature and all native couplings in the declared subspace.
Residual acquisition is checkpointed; parent PES grids and immutable spectra
are reused. The harmonic product spectrum reuses shifted parent eigenwindows,
and the native window uses the exact largest target after spectator ZPE is
subtracted. No unnecessary high-energy eigenlevels are requested.

Oracle verification passes nine tests, including tensor-projection equality,
checkpoint reuse, spectral-window reuse and dependency guards. On a small
frozen S0 molecular example, the direct/collapsed matrix difference is
9.10e-13 cm^-1. A separate small 4D synthetic benchmark gives 5.64x median
speedup, with maximum matrix difference 5.10e-11 cm^-1. This is an algorithm
timing, not a full molecular FGR speedup. `verify_native_mode_extension.py`
records the measurements and verified source hashes before queue release.

### Compiled native potential acquisition

ARCHITECT's general `native_energy_plan.CompiledNativeEnergyPlan` compiles an
unchanged resident native field into an energy-only evaluator. Primitive values
are computed once per geometry; scalar factors and support-bond groups are
reused across the complete term catalog. Gaussian electrostatics, Exp-PE/UFF
energies and continuous topology path attenuation are evaluated directly in the
compiled kernel. Topology is recomputed at every geometry, using the reference
owner's cutoff and path rules. Unsupported atlases/policies raise an explicit
error. No term pruning, derivatives, refit, or fast-math reassociation enter.

On Oracle, three repeats over 256 representative 4D geometries give median
times 8.703 -> 0.239 s for S0 (36.35x) and 4.778 -> 0.0807 s for T1 (59.19x).
These timings exclude construction/JIT and measure energy acquisition, not
complete FGR throughput. Maximum energy differences are 1.63e-7 and 7.49e-8
cm^-1; the first 16 single-mode eigenlevels change by at most 1.39e-7 and
5.69e-8 cm^-1. Evidence and verified source hashes:
`docs/reports/native_energy_plan_20261024/verification.json`.

`verify_compiled_native_energy.py` runs 16 energy, extension and dependency
contracts plus molecular comparisons before queue release. The inclusion driver
uses the compiled plan while retaining the reference energy origin.
`--resume-acquisition-from` copies only a flushed immutable residual prefix,
and only if the parent-potential samples are bitwise identical. Original live
files are never altered. `--queue-name` and `--resume-from-queue` permit a
separate accelerated queue to reuse completed parent grids and published
prefixes. Replacing a coordinator does not terminate its scientific workers.

### Mehler norm without the rectangular occupation tensor

The general `gaussian_number_moment` owner preserves the existing arithmetic
for small Cartesian grids. When that grid exceeds its resource budget, it
uses `gaussian_gram_on_lowering_closure`: every necessary occupation predecessor
is retained, and the exact finite-basis Gram matrix is contracted. No amplitudes
are pruned and the Gaussian transformation is not assumed unitary.

On the acquired four-mode T1 state, the table shrinks from 13286025 entries
to 211600. The moment agrees with the rectangular calculation at reported
double precision; warm evaluation takes 0.01279 versus 1.157 s (90.5x for
this contraction, not the full rate). `verify_native_mehler_closure.py`
records the molecular qualification and a combined 19-test suite in
`docs/reports/native_mehler_closure_20261024/verification.json`.

The queue can adopt live workers with `--resume-state`, and retry a prior
rectangular-Mehler-budget failure once, reusing its acquired residuals.
It never terminates adopted scientific processes or retries an unrelated
failure automatically.
