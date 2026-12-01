# LOCK: next scientific benchmark after the two-rotor DMTP case

## Choice and external observables

Use malonaldehyde (3-hydroxypropenal) to test non-torsional proton-transfer
tunneling coupled to overall rotation. Tanaka *et al.*, *J. Chem. Phys.* **163**,
074305 (2025), DOI [10.1063/5.0278646](https://doi.org/10.1063/5.0278646),
report more than 200 Q-branch and 50 P/R-branch tunneling–rotation lines from
590 to 760 GHz. Their ground-state splitting is
647046.1640(40) MHz and their tunneling–rotation interaction constant is
45.8004(24) MHz. These published values are external targets, not prescribed
parameters of a QM-only calculation.

## Existing capabilities and missing scientific link

- LOCK already accepts a nonperiodic, confined-coordinate DVR and
  coordinate-dependent potential, kinetic metric, rotation–LAM coupling, and
  rotational tensor.
- The periodic ORACLE scan extension certifies cyclic rotor translations.
  A separate confined-path inference now derives all isotope-preserving
  reversal operations from an ordered Cartesian path and certifies them on
  the complete geometry grid. Its coupling to the full benchmark surface
  remains to be qualified.
- The benchmark must retain the Cartesian action on every atom and the
  compensating rotation of the molecular frame. A guessed `C2` or a manually
  declared proton-transfer coordinate would not exercise the claimed automatic
  ORACLE–SMITH–LOCK path.

## Reusable local calculations found

- The main `nano-MATRIX` checkout already has a 13-point MP2/def2-TZVP
  transition-mode predictor path, including both signs of the coordinate,
  in `runs/malonaldehyde_mp2_qim/qim_points_manifest.json`. Its manifest
  identifies every XYZ as `predictor_only`: these are suitable to qualify
  geometry and symmetry, but not a relaxed tunneling potential.
- `benchmarks/pdvci/molecular/malonaldehyde/results/high_level_reference/`
  in that checkout contains a relaxed path, surface fits, multichannel DVR
  results, and metadata identifying the fitted CCSD(T)(F12*) PES of Mizukami,
  Habershon, and Tew, *J. Chem. Phys.* **141**, 144310 (2014),
  DOI 10.1063/1.4897486. Its six-low-mode, 16-channel reduced result is
  19.0528 cm$^{-1}$; the cited DMC result on that PES is 21.0(4) cm$^{-1}$.
  These are useful independent checks on any new LOCK contraction, not
  substitutes for measured rotational transition frequencies.
- The `SMITH_JCTC_data` desktop dataset also contains a malonaldehyde
  minimum-coordinate-path case. The JCTC/SMITH benchmark logs are
  stationary-point and coordinate-construction evidence, not a complete
  rotation–tunneling spectrum.

The existing MP2 predictor path was used to qualify a new general ORACLE
confined-path PI inference. It yields four operations: identity, two distinct
operations reversing all 13 grid points, and their product fixing the grid.
The maximum geometry residual is $6.01\times10^{-10}$ Å. The two reversal
operations arise because this path is planar; both must be retained because
their frame actions differ. The ORACLE contract passes through the existing
Cartesian metric builder and frame transport into the LOCK surface metadata.
This is a symmetry qualification only. No new tunneling splitting or
spectroscopic agreement is inferred from the predictor geometries.

## Sequential gates

1. **Geometry and symmetry.** SMITH constructs a continuous, confined path
   between equivalent minima through the transfer region. ORACLE proposes
   atom permutations from the two endpoint geometries, admits only operations
   that map the complete path onto itself within a declared Cartesian
   tolerance, and derives the involution on the ordered DVR grid. Check
   closure, involution, mass preservation, frame compensation, and covariance
   of the kinetic and rotational tensors. Stop before expensive QM work if the
   action cannot be certified.
2. **QM prediction.** On a small path grid, construct the potential and full
   Cartesian metric with existing TRINITY/ESALC and `matrix-dvr` machinery.
   Use LOCK's confined DVR for the $J=0$ doublet and then its coupled
   rotation–LAM solver. Benchmark the dominant kernels before increasing the
   grid. Refine the path and contraction until the predicted splitting and
   selected rotational intervals are stable under both refinements; retain
   the unadjusted QM prediction.
3. **Spectroscopic comparison.** Obtain the assigned measured transitions
   from the primary article or its supplement, recording source and units.
   Compare the QM-only splitting and line predictions with the published
   observables. If a refinement is justified, declare QM predicates before
   fitting and hold out complete rotational transition families. Evaluate
   line positions, splitting, and $J$ dependence on the withheld families.
   Do not choose operators or predicate widths from those withheld residuals.

## High-level path qualification completed

The reusable diagnostic
`examples/lock/malonaldehyde_pes/qualify_high_level_path.py` reads the
published-PES relaxed path without altering its source repository. ORACLE
detects the saddle `C2v` operations and reconstructs the 49-point path from
the 25 archived nonnegative points. The two well-exchange operations agree
on these planar geometries within $8.9\times10^{-15}$ Å. Full-grid PI
certification gives four operations and maximum mass-weighted RMSD
$2.7\times10^{-15}$ Å. Potential, reduced kinetic metric $F$, rotational
tensor $R$, rotation–LAM vector $\rho$, and geometric scalar all satisfy the
corresponding group covariance; the largest relative residual is
$9.7\times10^{-6}$ for $\rho$.

The qualification exposed a general numerical defect in LOCK's confined DVR:
squaring its centered first derivative decoupled alternating grid points and
produced spurious low doublets. The confined diagonal kinetic term now uses a
positive Dirichlet edge-flux discretization. Dense assembly and matrix-free
action agree exactly on one- and two-coordinate checks. As an independent
control, LOCK with the archived constant mass and 49 source points gives
30.886 cm$^{-1}$, compared with 30.917 cm$^{-1}$ from the archived
1200-interior-point DVR using a different interpolation.

| Complete grid | Electronic 1D splitting with induced path metric (cm$^{-1}$) | Constant-mass control (cm$^{-1}$) |
| ---: | ---: | ---: |
| 49 | 0.4350 | 30.8855 |
| 97 | 0.4127 | 30.9338 |
| 193 | 0.4067 | 30.9419 |
| 385 | 0.4052 | 30.9437 |

The extra grid points interpolate the same 25 electronic calculations; they
do not add QM information. The induced metric and constant-mass models are
different one-coordinate Hamiltonians. Their splitting difference is not a
disagreement between two implementations of the same operator. Neither
includes transverse bath dynamics or a dipole surface, so neither is a
qualified rotational spectrum or a prediction of the measured splitting.
The archived six-mode multichannel surface is the next physical model to
connect to LOCK before comparison with assigned experimental lines.

Gate 1 now has certified discrete actions and tensor covariance on the
high-level path. Gate 2 requires a multidimensional bath-aware surface and
independent convergence in both the LAM grid and channel contraction. No
malonaldehyde spectral agreement is claimed in the manuscript.

## Multichannel handoff and the remaining rotational coupling

The existing six-mode channel Hamiltonian was imported directly into LOCK as
a sparse 9360-dimensional operator (1,124,496 nonzero entries). LOCK's lowest
four eigenvalues agree with the archived calculation to
$9.5\times10^{-11}$ cm$^{-1}$; the ground splitting is
19.0528156350 cm$^{-1}$. The largest of the four eigenpair residual norms
is $2.2\times10^{-7}$ cm$^{-1}$. The original local energies and nearest
neighbor channel overlaps were recovered from the finite-difference archive;
their largest energy difference is $1.1\times10^{-11}$ cm$^{-1}$, and the
overlap singular values remain below one. This verifies a lossless sparse
handoff, without refitting the Hamiltonian.

The published PES implementation was compiled locally only for geometry
reconstruction. All 357 archived positive-branch $(q,u)$ energies evaluate
exactly from those Cartesian geometries. ORACLE then generates the partner
branch, certifies its four-element PI group on the full $41\times17$ grid,
and verifies the covariance of the potential, $F$, $\rho$, $R$, and the
geometric scalar. The largest relative tensor residual is
$1.5\times10^{-12}$. Contracting the rotational tensor into the lowest
two channel eigenstates yields principal values (MHz)
$(3365.25,5105.12,9930.04)$ and $(3351.37,5070.18,9940.11)$; this is a
first-order tensor matrix element, not a complete spectrum.

The two-coordinate metric has a maximum normalized off-diagonal element
$|F_{qu}|/\sqrt{F_{qq}F_{uu}}=0.933$. LOCK now reassembles the channel
Hamiltonian with positive axial edge fluxes and a Hermitian mixed derivative,
transported by the archived channel-overlap matrices. With the constant
source metric, this reproduces the archived second-order levels within
$1.7\times10^{-11}$ cm$^{-1}$ (also for channel subsets of 1, 4, and 8).
With the geometry-derived metric and scalar potential, the 16-channel
splitting is 4.177208 cm$^{-1}$; the corresponding 8-channel result is
4.180691 cm$^{-1}$. Removing $F_{qu}$ gives 7.467534 cm$^{-1}$, and
removing the geometric scalar gives 4.929839 cm$^{-1}$. Arbitrary complex
local-channel phase changes alter the first two levels by at most
$3.8\times10^{-10}$ cm$^{-1}$.

The same channel transport enters the contracted Watson rotation--LAM
linear and quadratic operators. Its $J=0$ block exactly returns the
reassembled vibrational eigenvalues. The lowest three $J=1$ eigenvalues,
relative to the $J=0$ ground level, are 8498.079, 13267.923, and
15017.722 MHz. These values qualify implementation paths and reveal large
physical sensitivity to the geometric metric. They are not assigned
spectroscopic lines. In particular, the source local bath eigenstates were
obtained using a constant-mass outer-coordinate Hamiltonian; replacing its
outer kinetic term with the metric of a relaxed Cartesian manifold while
retaining those local energies is a hybrid effective model. The corresponding
Born--Huang/nonadiabatic terms and possible double counting of geometric
contributions must be derived and checked before physical interpretation.
Grid and local-basis convergence, a symmetry-resolved state assignment,
and direct comparison with measured lines are also required before the
manuscript can claim a malonaldehyde spectrum.

## First native assigned-line fit

LOCK now ingests the official 2024 CDMS `3-HP.lin` data, including blended
component weights, and refines a general contracted local-channel model.
The fit varies the tunneling origin, $A$, $B$, $C$, and the five Watson
quartic coefficients independently for the two tunneling states. The
off-diagonal rotation--LAM matrices remain fixed at their geometry-derived
QM values. The 17 fitted coordinates all carry explicit QM predicates with
declared model-discrepancy widths; the experimental Jacobian itself has full
rank 17.

The $J\leq8$ training set contains 64 frequencies and has WRMS 0.708 and
RMS 0.0105 MHz. Fifteen frequencies excluded deterministically before the
fit have WRMS 0.917 and RMS 0.0268 MHz. A separate extrapolation over 27
frequencies at $J=9$--10 has RMS 0.1002 MHz and WRMS 8.49. The latter result
identifies the next operator increment: sextic centrifugal distortion is
needed before extending the fitted range.

| coefficient | QM start (MHz) | fitted (MHz) | change |
|---|---:|---:|---:|
| tunneling gap | 125229.550 | 647046.204 | +416.69% |
| $A_0$ | 9893.763 | 9833.835 | -0.61% |
| $B_0$ | 5123.958 | 5212.531 | +1.73% |
| $C_0$ | 3374.178 | 3404.388 | +0.90% |
| $A_1$ | 9896.602 | 9846.068 | -0.51% |
| $B_1$ | 5113.137 | 5158.730 | +0.89% |
| $C_1$ | 3369.881 | 3383.223 | +0.40% |

The fitted gap is 21.58314 cm$^{-1}$. Its very large displacement from the
4.17721 cm$^{-1}$ hybrid QM start is the scientifically relevant result:
the current relaxed-manifold metric combined with local states from the
constant-mass source Hamiltonian is a useful effective basis but not a
predictive ab initio tunneling model. By contrast, all six rotational
constants move by less than 1.8%. No molecule-specific correction function
or manual line reassignment enters the fit. State labels are propagated with
an IDIAG continuation through high-$J$ avoided crossings.

The general fitter now also supports all seven Watson sextic coefficients per
contracted state. With $J\leq15$ in the fit, all 31 parameters have full data
rank. The 208 training frequencies have RMS 0.0131 MHz and WRMS 0.811, while
52 deterministically held-out frequencies within the same $J$ range have RMS
0.0211 MHz and WRMS 1.038. A separate set of 260 untouched frequencies at
$J=16$--20 has RMS 0.255 MHz and maximum absolute residual 1.451 MHz. Its
WRMS of 18.54 prevents an uncertainty-level extrapolation claim and marks the
remaining model error quantitatively.

The earlier large high-$J$ failure was an assignment defect rather than a fit
minimum. The native rotor now transports $K_a$ labels adiabatically from the
slightly asymmetric prolate limit through asymmetry and centrifugal
distortion, then applies the IDIAG $K_c$ ordering inside each $K_a$ pair. The
coupled solver performs a global bijective match to the complete product
basis at every parameter point. For the 692 levels used by the extended fit,
the median assignment overlap is 0.99987, the fifth percentile is 0.99882,
and no level is below 0.5. The overlap distribution and least-pure quantum
label are written to the fit artifact so that ambiguous assignments remain
visible for any molecule.
