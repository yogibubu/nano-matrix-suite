# LOCK: malonaldehyde multichannel handoff

The source calculations are in the existing `nano-MATRIX` checkout under
`benchmarks/pdvci/molecular/malonaldehyde/results/high_level_reference/`.
No source archive is copied here. The fitted PES is Mizukami, Habershon, and
Tew, *J. Chem. Phys.* **141**, 144310 (2014), DOI 10.1063/1.4897486.
Its [Fortran implementation](https://github.com/christophevaillant/pimd-tunneling/blob/master/pes_malonaldehyde.f90)
is identified by the source archive's metadata.

`qualify_high_level_path.py` checks the one-dimensional relaxed path and the
confined-DVR kinetic discretization. `qualify_multichannel.py` reads the
archived 9360-dimensional sparse local-channel Hamiltonian, recomputes its
four lowest eigenpairs with LOCK, recovers local energies and neighbor
overlaps, and reconstructs the two-dimensional Cartesian grid. It requires
a locally compiled PES library with the C wrapper already present in the
source benchmark. The published Fortran source is kept outside this repo.

Example, from the LOCK repository root:

```sh
SOURCE_DIR=/path/to/nano-MATRIX/benchmarks/pdvci/molecular/malonaldehyde
PES_DIR=/path/to/local/pes/source
gfortran -O2 -fPIC -shared "$PES_DIR/pes_malonaldehyde.f90" \
  "$SOURCE_DIR/pes_eval_c.f90" -o "$PES_DIR/libmalonaldehyde_pes.dylib"
PYTHONPATH=packages/matrix-chem/src:packages/matrix-dvr/src:packages/matrix-rovib/src:packages/matrix-core/src:packages/matrix-numerics/src \
  python examples/lock/malonaldehyde_pes/qualify_multichannel.py \
  "$SOURCE_DIR/results/high_level_reference" "$PES_DIR/libmalonaldehyde_pes.dylib"
```

The source Hamiltonian uses constant outer-coordinate masses and transported
local-channel overlaps. LOCK's new edge-flux reassembly with the same constant
metric reproduces the source second-order DVR levels within
`1.7e-11 cm^-1`; this is checked separately for 1, 4, 8, and 16 channels.
The public `pes_malonaldehyde.f90` source used for the frozen rerun has
SHA-256 `b3e48e09cb38e2f93b8170d9a5b0215b35da3d5190c00706f8737fb147207907`.
After generating the qualification and contracted model, validate the complete
chain with:

```sh
python tools/validation/validate_lock_malonaldehyde_end_to_end.py \
  --regenerated-model /tmp/malonaldehyde_general_lam_model.npz \
  --out docs/reports/lock_malonaldehyde_end_to_end_20261017.json --check
```

The frozen rerun passes the complete end-to-end checks. ORACLE derives `C2v` and the PI action,
SMITH supplies both nonperiodic coordinates, the general-LAM transfer is exact,
the contracted NPZ is byte-identical, and automatic model selection again
chooses octic Watson plus RAS8.
The production reduction starts from the Bowman $Q_{im}$ construction: a
fixed, rectilinear, mass-scaled imaginary transition-state normal coordinate is
scanned while the orthogonal modes are relaxed. The multichannel extension
retains one rectilinear transverse coordinate and contracts the remaining bath.
Its constant-mass order-four DVR splitting is `19.052816 cm^-1`; the second-order 1-, 4-, 8-,
and 16-channel values converge from `19.224868` to `19.136496 cm^-1` and
reproduce the archived Hamiltonian to better than `6e-11 cm^-1`. The basic
Bowman approximation omits the variable effective mass and associated VAM.
SMITH now selects this coordinate automatically from any certified index-one
saddle, mass-weights it for the requested isotopologue, and attaches the
characters of the ORACLE symmetry actions. For this case the automatically
constructed direction has unit overlap with the archived $Q_{im}$ mode. LOCK
consumes the same versioned contract and rejects periodic or index-two inputs.
The production rotational blocks therefore contract only the geometry-derived
inverse inertia. Their `J=0` block recovers the production vibrational levels
exactly, and the first three `J=1` levels relative to the ground state are
8470.364, 13295.290, and 15035.164 MHz.

For comparison, the geometry reconstructed along the relaxed path defines a
strongly coupled induced two-coordinate metric with maximum normalized
off-diagonal element 0.933. This deliberately separate diagnostic gives
`4.177208 cm^-1` with 16 channels and a geodesic-grid extrapolation of
`3.09517(251) cm^-1`. It reproduces the known failure of an arc-length or MEP
kinetic coordinate for malonaldehyde rather than a convergence target for the
physical model. The direct Cartesian audit still establishes that the local
contraction is separable from the two explicit coordinates: its largest
outer/local metric block is `3.97e-14`. Local phase changes affect the induced
metric diagnostic by less than `4e-10 cm^-1`.

## Ab initio dipole surface and physical catalog

`dms_campaign.py` prepares, resumes, migrates, and collects a symmetry-reduced
GDV campaign. It records input and output digests, rejects a remote workdir
from the wrong host, and completes the negative transfer branch using the PI
action supplied by ORACLE. The present B3LYP/6-31+G(d) surface uses 30 spline
training points and 20 independent validation points. Its validation RMS is
`0.004388 D`, maximum error is `0.014266 D`, and PI covariance error is
`1.9e-14 D`.

The DMS is contracted with the same production $Q_{im}$ wavefunctions as the
rotational tensors. `build_physical_catalog.py` then produces the complete
electric-dipole catalog through a requested $J$. The frozen $J\leq15$ catalog
contains 7304 transitions above a relative intensity threshold of $10^{-6}$.
A blind comparison, with no adjusted parameter, against the 21 resolved CDMS
parent-preserving rotational lines through $J=3$ gives RMS `277.170 MHz` and
maximum absolute residual `586.124 MHz`. Three low-$J$ tunneling-changing
lines give RMS `35067.048 MHz`; this separately exposes the remaining
`2.5303 cm^-1` gap error before refinement. These values are the documented
ab initio baseline.

## Assigned-line fit

`fit_cdms.py` reads the official 2024 CDMS SPFIT line list, preserves its
blend weights, and fits a general contracted two-state Hamiltonian. The
off-diagonal rotation--LAM coefficients remain fixed at their QM values;
the fitted coordinates are the tunneling origin, three rotational constants,
and five Watson quartic constants for each state. All 17 coordinates carry
explicit, auditable QM predicates.

```sh
PYTHONPATH=packages/matrix-chem/src:packages/matrix-dvr/src:packages/matrix-rovib/src:packages/matrix-numerics/src:packages/matrix-core/src \
  python examples/lock/malonaldehyde_pes/fit_cdms.py \
  examples/lock/malonaldehyde_pes/multichannel_effective_model.npz \
  --fit-j-max 8 --validation-j-max 10 \
  --output examples/lock/malonaldehyde_pes/cdms_j8_fit.json
```

The 64 training frequencies give WRMS 0.708. The 15 deterministically held-out
frequencies within the fitted range give WRMS 0.917 and RMS 0.0268 MHz. The
27 additional frequencies at $J=9$--10, which are never fitted, give RMS
0.1002 MHz; their WRMS 8.49 shows where sextic terms become necessary.
The experimental data alone have full rank 17.

The same driver can include the seven Watson sextic terms per state:

```sh
PYTHONPATH=packages/matrix-chem/src:packages/matrix-dvr/src:packages/matrix-rovib/src:packages/matrix-numerics/src:packages/matrix-core/src \
  python examples/lock/malonaldehyde_pes/fit_cdms.py \
  examples/lock/malonaldehyde_pes/multichannel_effective_model.npz \
  --fit-j-max 15 --validation-j-max 20 --distortion-order 6 \
  --output examples/lock/malonaldehyde_pes/cdms_j15_sextic_fit.json
```

This 31-parameter fit has full experimental and augmented rank. Its 208
training frequencies give RMS 0.0131 MHz and WRMS 0.811; 52 held-out
frequencies inside the fitted range give RMS 0.0211 MHz and WRMS 1.038.
The 260 untouched $J=16$--20 frequencies give RMS 0.255 MHz. The latter
WRMS is 18.54, so further physical operators or a higher-order expansion
would be required before claiming uncertainty-level extrapolation.

Assignments are made by the native rotor IDIAG continuation at the current
fit parameters, followed by a global one-to-one match between the coupled
eigenvectors and all LAM-state $\otimes$ rotor-state products. This avoids
expectation-value label swaps at high-$J$ avoided crossings. The artifact
records the assignment overlaps: over the 692 levels used here the median is
0.99987, the fifth percentile is 0.99882, and no overlap is below 0.5. These
diagnostics are part of the general fit result and are not specific to this
molecule.

## Structured extrapolation residuals

`analyze_residuals.py` reconstructs every blended assignment, verifies the
line-list digest, and groups only the 260 frequencies that were excluded from
the fit:

```sh
PYTHONPATH=packages/matrix-chem/src:packages/matrix-dvr/src:packages/matrix-rovib/src:packages/matrix-numerics/src:packages/matrix-core/src \
  python examples/lock/malonaldehyde_pes/analyze_residuals.py \
  examples/lock/malonaldehyde_pes/cdms_j15_sextic_fit.json \
  --output examples/lock/malonaldehyde_pes/cdms_j15_residual_analysis.json
```

| excluded family | count | bias (MHz) | RMS (MHz) | maximum (MHz) |
|---|---:|---:|---:|---:|
| state 0 rotational | 88 | -0.0720 | 0.1073 | 0.4537 |
| state 1 rotational | 105 | +0.0130 | 0.1446 | 0.5948 |
| tunneling-changing | 67 | +0.2534 | 0.4527 | 1.4515 |

The RMS rises monotonically from 0.0267 MHz at $J=16$ to 0.4471 MHz at
$J=20$. The largest residuals are blended tunneling-changing Q-branch lines:
for $K_a\geq15$ this family has bias 0.391 MHz and RMS 0.643 MHz. The same
analysis evaluates ten state-specific octic diagonal signatures without
putting them into the reported fit. Their in-sample diagnostic RMS is
0.112 MHz, and leave-one-$J$-out RMS is 0.135 MHz, compared with the
0.255 MHz baseline. The diagnostic improves $J=18$--20 but degrades
$J=16$--17. It therefore supports implementing and independently validating
the complete octic Watson operator family; it does not justify an empirical
residual correction. The remaining concentration in tunneling-changing lines
also requires a separate test of higher-order rotation dependence of the
tunneling interaction.

| coefficient | QM start (MHz) | fitted (MHz) | relative shift |
|---|---:|---:|---:|
| tunneling gap | 571189.043 | 647046.267 | +13.28% |
| $A_0$ | 9930.045 | 9833.850 | -0.97% |
| $B_0$ | 5105.119 | 5212.528 | +2.10% |
| $C_0$ | 3365.252 | 3404.385 | +1.16% |
| $A_1$ | 9940.112 | 9846.062 | -0.95% |
| $B_1$ | 5070.184 | 5158.726 | +1.75% |
| $C_1$ | 3351.368 | 3383.228 | +0.95% |

The Bowman $Q_{im}$ prediction starts at 19.0528 cm$^{-1}$ and refines to
21.5831 cm$^{-1}$, a 13.28% change. The rotational tensor starts differ from
the fitted constants by at most 2.10%. The induced-metric values near 3--4
cm$^{-1}$ are retained only as the negative control described above. The
contracted effective Hamiltonian fits the assigned lines without
molecule-specific correction functions.

## Octic and tunneling-interaction model selection

LOCK now exposes the complete nine-parameter Watson octic family in both A
and S reductions. The terms are available through the public rotational
contract, the native Hamiltonian, WMS-Rot import, contracted rovibrational
models, spectral fits, and the local-channel fitter. Zero octic constants
give exactly the previous Hamiltonian. The local-channel API also implements
the general reduced-axis-system tunneling interaction through eighth order for
an arbitrary pair of contracted states and for the `ab`, `ac`, or `bc` axis
pairs; the phase is inherited from the QM contracted matrix element.

The octic extension was fitted from the converged sextic solution rather than
from a new initial guess:

```sh
PYTHONPATH=packages/matrix-chem/src:packages/matrix-dvr/src:packages/matrix-rovib/src:packages/matrix-numerics/src:packages/matrix-core/src \
  python examples/lock/malonaldehyde_pes/fit_cdms.py \
  examples/lock/malonaldehyde_pes/multichannel_effective_model.npz \
  --fit-j-max 15 --validation-j-max 20 --distortion-order 8 \
  --initial-fit examples/lock/malonaldehyde_pes/cdms_j15_sextic_fit.json \
  --output examples/lock/malonaldehyde_pes/cdms_j15_octic_fit.json
```

The octic constants carry zero-centered `2e-12 MHz` predicates, consistent
with their expected scale. Only 33 of the 49 experimental parameter
directions are identifiable, so the result is explicitly marked
`predicate_regularized`. It gives training RMS 0.01311 MHz, internal-holdout
RMS 0.02162 MHz, and untouched $J=16$--20 RMS 0.25760 MHz. The corresponding
sextic values are 0.01313, 0.02110, and 0.25523 MHz. The added parameters do
not improve predictive performance and are therefore not promoted into the
qualified model.

Allowing the quadratic tunneling amplitude to vary, or enabling the complete
rotation-dependent tunneling family, leaves the experimental Jacobian rank
deficient and the nonlinear optimizer unconverged. These candidates are
rejected rather than reported as spectroscopic solutions. The qualified
low-$J$ benchmark consequently retains the full-rank sextic model and the QM
tunneling interaction. `cdms_j15_model_selection.json` records the numerical
decision and the rejected-candidate diagnostics.

## Automatic full-order fit through J=50

The production driver now discovers the CALPGM line layout, two-state local
channel topology, S reduction, octic Watson truncation, and eighth-order `ab`
RAS interaction from the input files. It also verifies the official line-list
SHA-256 digest. No operator list, state pair, axis pair, or parameter order is
selected by molecule-specific code. `matrix lock inspect-calpgm` writes the
corresponding versioned project manifest and rejects checksum mismatches.

The continued 58-parameter fit uses 3464 training frequencies through
$J=50$, 865 deterministic holdout frequencies in the same range, and 1152
external validation frequencies at $J=51$--60. It terminates by `xtol` after
three evaluations from the preceding checkpoint. The augmented Jacobian has
full numerical rank 58; the experimental Jacobian has rank 56, so the result
is reported as `predicate_regularized`. Training RMS is 0.04801 MHz, the
in-range holdout RMS is 0.06070 MHz, and the $J=51$--60 extrapolation RMS is
0.43179 MHz. The largest residual over all 5481 frequencies is 2.63070 MHz.
The fitted parameters, uncertainties, aggregate residual metrics, checksums,
and continuation metadata are stored in `cdms_j50_full_fit.json`; the full
per-line table is reproducible from the checksummed source and is identified
by its own SHA-256 digest in that artifact.

### Residual structure, subspace IDIAG, and hierarchical selection

The 1152 prospective frequencies at $J=51$--60 were analyzed before any
further model selection. Their RMS rises from 0.1349 MHz at $J=51$ to
0.7910 MHz at $J=60$. State-0 and state-1 rotational lines give 0.4272 and
0.3939 MHz, respectively; tunneling-changing lines give 0.6029 MHz. Thus the
remaining trend is distributed across both diagonal rotation and the
rotation-dependent tunneling interaction. The complete grouping by $J$,
$K_a$, branch, state, blend status, and the twenty largest residuals is in
`cdms_j50_full_residual_analysis.json`.

IDIAG now matches the projector of every quasi-degenerate symmetry subspace
before using individual eigenvector character as a tie breaker. With a
$10^{-3}$ MHz subspace tolerance, the minimum individual overlap is 0.485,
but the minimum invariant subspace overlap is 0.713 and no assigned level is
below 0.5. This distinguishes arbitrary rotations within a near-degenerate
pair from a genuine assignment failure.

The automatic hierarchy compared three nested, converged models without using
training RMS as a decision criterion:

| model | parameters | in-range holdout RMS (MHz) | prospective RMS (MHz) |
|---|---:|---:|---:|
| sextic + RAS8 | 40 | 0.14812 | 1.69970 |
| octic + RAS6 | 56 | 0.05378 | 1.15106 |
| octic + RAS8 | 58 | 0.06070 | 0.43179 |

Both promotions pass the declared prospective-improvement and holdout guards;
`cdms_j50_hierarchy.json` therefore selects octic + RAS8. A separate extension
of the fitted interval to $J=55$ worsened prediction over $J=56$--65 to
0.9014 MHz, while extension to $J=60$ produced nonphysical high-order
crossings above $J=65$. These rejected calculations are not promoted as
artifacts. They show that refitting the same eighth-order polynomial cannot
safely extend its domain.

The hierarchy artifact now separates model necessity from parameter
identifiability. The sextic + RAS8 model has 40 experimental directions for 40
parameters. Octic + RAS6 has 55 experimental directions for 56 parameters,
and octic + RAS8 has 56 for 58. Both octic promotions are therefore necessary
by prospective validation, while one and two linear combinations,
respectively, are stabilized by the declared predicates. No direction in the
selected model remains unresolved after predicates are included. New fits also
write the right-singular experimental projector for every parameter, the
dominant scaled coefficients of every null direction, family summaries, and
the largest augmented correlation. This avoids assigning a null combination
to an individual constant merely because its formal standard error is small.
At the saved solution, both null directions are dominated by combinations of
the state-specific octic $L_{JK}$, $L_{KKJ}$, $L_K$, and $l_3$ constants; the
first also contains appreciable RAS $F_{JKK}$ and $F_{KK}$ character. They are
therefore reported as coupled null combinations rather than as two removable
individual constants.

The decoded CALPGM inventory is completely represented through diagonal
order 8 and RAS order 8. Consequently no omitted operator already present in
the reference model explains the trend. The next formal frontier is the
diagonal decic family together with tenth-order rotation-dependent RAS terms,
but the current model-selection decision is to stop at order 8. The selected
model already has two directions that are not separated by the experimental
rows, and extending the fitted range with the same model worsens or
destabilizes extrapolation. Order 10 is reopened only if additional independent
high-$J$/$K_a$ data increase the experimental rank and the complete general
operator family improves a predeclared prospective block without producing
crossings. No molecule-specific correction is used.
