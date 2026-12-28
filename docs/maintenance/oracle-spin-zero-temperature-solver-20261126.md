# Internal spin xTB: bounded zero-temperature orbital recovery

The zero-temperature checks of the frozen Fe spin profile exposed failures
of the ordinary Aufbau/DIIS fixed-point iteration for carbonyl and ammine
complexes. Changing damping or using a thermal seed did not resolve those
cases. A new recovery route minimizes the resident spin energy directly over
the occupied orbital subspaces at the requested zero temperature.

`spin_orbital_solver.py` receives the same energy/Fock callback as the ordinary
SCF owner. It adds no fitted energy term. Antisymmetric matrix exponentials
preserve AO-metric orthogonality, integer occupations and each channel's
electron count. The gradient with respect to finite rotation parameters uses
the exact matrix-exponential Frechet derivative. Positive gap scaling improves
conditioning; up to two recentered charts share a single budget of at most
200 optimization iterations. The energy functional is unchanged by these
numerical choices.

`recover_scf=True` tries this route after a failed dense zero-temperature SCF.
Incomplete optimizer states are numeric checkpoints; a resumed optimizer
reuses the saved density. A completed state is reused by the ordinary strict
checkpoint owner. Finite-temperature and sparse routes retain their existing
solver protocols.

Convergence requires a physical occupied–virtual energy-gradient maximum
below 1e-6 Hartree. The optimizer's success flag or its parameter-space gradient
alone cannot certify convergence: the exponential chart can be singular.
Results identify `unrestricted-orbital-minimization` as their solver and retain
the actual final density and energy steps separately from the physical
stationarity criterion. Occupied and virtual subspaces are separately
canonicalized for the existing analytic nuclear gradient and response owners.

A corresponding integer-occupation stability check uses the actual orbital
energy Hessian and analytic density-to-Fock response. It retains directions
with negative orbital-energy gaps and avoids division by a vanishing gap.
Common-orbital singlet and fixed-channel unrestricted tangent spaces remain
distinct. This tests a local determinant minimum, not a global ground state.

## Qualification

All numerical work ran on verified `oracle.sns.it`. The frozen four-complex
holdout panel was evaluated at zero temperature with both the published and
candidate Fe constants: **all 16 native states converged and passed their
appropriate orbital-stability checks**. Parameters were unchanged from the
earlier training fit. Preserved completed zero-T and 300 K checkpoints supplied
numeric guesses; all output properties were requalified under the new source.

The difficult Fe(II) carbonyl6 quintet converged in 173 orbital iterations with
the original constants and 137 with the candidate. The final physical orbital
gradient maxima were 2.06e-7 and 1.96e-7 Hartree, respectively. The other
recovered examples required 22–44 orbital iterations.

Independent tests cover the finite-rotation gradient, AO metric and particle
number constraints, lowering of the actual energy, the real carbonyl recovery,
analytic nuclear gradient and Hessian-vector products against one fixed
displacement stencil, and reuse of a completed checkpoint without restarting
the calculation.

The final targeted regression suite passed **291 tests**, with two optional
platform/backend skips and no failures or errors. Compact source fingerprints,
state stability reports and final native predictions are retained in
`docs/reports/oracle_spin_calibration_20261126/zero-temperature-native-verification.json`.

The independent PBE0 reference study uses integer-occupation RKS for singlets
and ROKS for every open-shell holdout, with the same geometries, functional,
basis, grid and density-fitting auxiliary basis. Its actual common-orbital
gradient and Hessian are checked independently of optimizer return flags.
The original 300 K training parameters remain frozen. Zero-temperature native
and spin-adapted reference predictions must pass the original complete-coverage,
MAE and maximum-error gates before a new scoped fit certificate can be issued.
Solver convergence alone does not validate the spin-gap fit.

## Completed independent validation

The frozen Fe profile passed the four-complex holdout gate at zero
temperature against PBE0/def2-TZVP with the spin-adapted orbital constraints
specified above. All eight reference states qualified. The mean absolute
gap error fell from 36.08 to 14.92 kcal/mol (58.6%), and the maximum
absolute error fell from 45.15 to 27.61 kcal/mol. No holdout entered the
fit. This qualifies the profile on the declared panel and protocol.

The final Fe(II) hexacarbonyl singlet has an orbital Hessian curvature of
0.690375910832 Eh and a freshly evaluated eigenpair residual of
9.96748847125e-9 Eh against the 1e-8 Eh threshold. The single-root Davidson
continuation reused 603 saved products and used a regularized positive
preconditioner. The separate three-root calculation served as a diagnostic
for the close low-lying modes.

The qualified profile, complete certificate and eight input reference
records are in `docs/reports/oracle_spin_calibration_20261126/spin-adapted-validation/`.
The earlier 300 K assessment remains in the parent directory. Oracle
retains the electronic and Krylov checkpoints outside Git.

Select `fe-pbe0-tzvp` in ORACLE's **Spin parameter profile** menu with the
`matrix-spgfn2` population method. The same name works in the CLI:

```sh
oracle analyze input.xyz -o output.xyzin --population-method matrix-spgfn2 --population-spin-profile fe-pbe0-tzvp
```

Pass `spin_profile="fe-pbe0-tzvp"` to `SpinPolarizedGFN2Calculator` or
`population_spin_profile="fe-pbe0-tzvp"` to ORACLE's Python analysis API.
The bundled profile is checked against its qualification certificate on
load. Omit the selection to use the published atomic constants. A custom
profile can still be selected by its JSON path.

For repeated analyses, set `method = "matrix-spgfn2"` and
`spin_profile = "fe-pbe0-tzvp"` under `[population]` in the ORACLE TOML.
A batch request can override that selection with `population_spin_profile`
and can set the same electronic options as the Python analysis request.
Custom profile paths are relative to the TOML or manifest that names them.
Batch resume uses a request and output fingerprint saved beside the output.

For native runs, ORACLE's reports show the density solver and the convergence
measure recorded in the output. The orbital minimizer reports its maximum
occupied–virtual energy gradient separately from the last density step.
The archived result also identifies the spin parameters and whether local
stability was checked.
