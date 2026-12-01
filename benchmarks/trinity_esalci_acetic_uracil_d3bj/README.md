# Acetic acid and uracil: ESALC-C versus GDV

The electronic calculations use B3LYP-D3BJ/6-31G* on Oracle. The molecular
geometries, `Freq=Anharm` output, and the displaced-point caches are retained
under each molecule's `reference/` directory and in the Oracle scratch run
`trinity-acetic-uracil-reference-20261010`. Large electronic output is ignored
by Git.

There are three distinct comparisons:

1. `external_gdv_comparison.py` compares the complete independent workflows.
   TRINITY uses separate Cartesian Hessians displaced along one mode at a time,
   with dimensionless step 0.16. GDV uses its own `Freq=Anharm` displacement and
   force-constant acquisition. Thus this comparison tests both the acquired
   fields and the vibrational solvers.
2. `punch_checkpoint_validation.py` reconstructs the cubic and semidiagonal
   quartic field from the central, positive and negative **numeric E/G/H point
   records** of one Gaussian job. Its normal-mode reference is the same job's
   formatted checkpoint; its independent force-constant reference is the
   binary checkpoint, exported as hexadecimal doubles. The checkpoint also
   supplies the full mixed quartic constants needed for Darling--Dennison
   polyad couplings; discarding them changes the acetic-acid IR intensities.
   An available Gaussian log is used only to audit the force field.
   The phase-matched Cartesian Eckart metric and TRINITY PT2D solver then
   give the first fundamental. The same-job check covers both
   acetic acid (37 points) and uracil (61 points).
3. `same_job_ir_validation.py` compares all 18 acetic-acid fundamental IR
   strengths with a separate UltraFine `Freq=Anharm` calculation. Its printed
   force field and full-precision RWF 719 dipole tensors are from the
   same electronic job. Fundamental intensities are read from their
   diagonalized polyad roots, which need not occupy the first 18 spectrum
   positions. The checkpoint harmonic intensities match within
   1.3e-6 km/mol; the maximum fundamental differences are 0.000059 cm^-1 and
   0.000817 km/mol. The numerical dipole displacements are aligned with the
   FCHK modal phases. The transition moments are transported perturbatively
   through second order before nine-state polyad mixing. Only directly
   coupled state pairs are excluded from external resolvents. The GDV Fermi
   threshold uses the bare mode coupling, so a spectator occupation does not
   spuriously exclude a three-quantum virtual contribution. This UltraFine
   property job is distinct from the
   SuperFineGrid punch-validation job.

| Molecule | Modes | Maximum harmonic difference (cm⁻¹) | Maximum fundamental difference, independent fields (cm⁻¹) | Maximum fundamental difference, common GDV field (cm⁻¹) |
| --- | ---: | ---: | ---: | ---: |
| Acetic acid | 18 | 0.0032 | 73.47 | 0.55 |
| Uracil | 30 | 0.0103 | 13.99 | 1.95 |

The common-field results support the ESALC-C/PT2D algebra. The larger
independent-field differences must not be presented as agreement with GDV:
they remain an acquisition and convergence issue, especially for the soft
acetic-acid torsion. The Fermi counts match GDV exactly (22 and 72), whereas
the reduced basis does not reproduce every GDV Darling-Dennison edge (GDV
counts 6 and 11, respectively). The acetic-acid property comparison provides
a separate IR check across both isolated and resonant fundamentals.
The isolated 991.829 cm^-1 transition-moment residual is resolved.
The same-job RWF 719 block supplies full-precision D1/D2/D3, while the
ESALC-C Watson Coriolis G'' is constructed analytically from the equilibrium
inertia and mass-normalized modes in the identical signed modal gauge as
F3/F4 and the properties. Gaussian and TRINITY intensities are 62.624981
and 62.624984 km/mol, respectively; their deperturbed moment norms differ
by only 1.1e-8 a.u. No fitted correction or displaced QM calculation is
involved. For resonant fundamentals, the closed L717 mechanical transition
moment removes each 1:2 and 1:1 pole before collecting the finite terms and
normalization. This resolves the former mid-IR polyad residual.
The selected acetic-acid mid-IR polyad retains the weak 1:1
Darling-Dennison matrix element between fundamentals already in the block,
even when that element is below the standalone resonance threshold.
Its TRINITY and Gaussian values are -1.513 and -1.497 cm^-1.
The 2:2 combination--overtone coupling is evaluated with the closed
curvilinear expression and selected using Gaussian's reduced-coupling test.
Its inclusion brings the nine-state polyad fundamental frequencies into
agreement with Gaussian to printed precision.

For uracil, same-job modal cubic and semidiagonal quartic derivatives agree
with the binary checkpoint within 1.81e-10 and 3.14e-9 atomic units.
After the final L717 cutoff and construction of the analytic phase-aligned
Coriolis metric, the first fundamental differs by 2.1e-7 cm^-1.
The uracil property block uses the opposite planar handedness from the FCHK
frame. The same-job analytic dipole Jacobian selects the corresponding proper
three-dimensional rotation and modal signs; its maximum mismatch is
1.23e-9 atomic units. The benchmark now reports all 30 uracil IR intensities.
The local result is `uracil/punch_checkpoint_validation.json`.
The general TRINITY acquisition uses the directional threshold for this
second screen by default. `final_force_constant_cutoff_au` can set a
different nonnegative threshold; `0.0` disables only the final screen.

## GDV-matched acquisition

The matched route uses one mass-weighted displacement of
`0.01 Å sqrt(amu)` for every normal mode. Gaussian follows molecular
symmetry; each returned Hessian, gradient, and dipole derivative is transported
from its standard orientation to the reference Cartesian Eckart frame.
The `ElectronicPoints` cache has a separate namespace for this route, so old
points acquired with symmetry disabled cannot enter the new stencil. However,
Cartesian tensor transport does not transport Gaussian's atom-centred DFT grid.
The `--gdv-step --cartesian-only` command now reads the high-precision L716
`PES.out` punch from one `Freq=Anharm` job and constructs every derivative
from its central and two displaced E/G/H records. The saved numeric artifact
is `acetic_acid/reference/pes_punch5.dat`. The `IOp(7/32=5)` punch retains
16 significant energy digits and 12 decimal places for Cartesian gradients
and Hessians. Checkpoint records 618 and 719 are
exported as hexadecimal doubles in `rwf618_hex.dat` and `rwf719_hex.dat`, so
the validation loses no digits to formatted output. The complete comparison
is in `acetic_acid/punch_checkpoint_validation.json`.
That compact report is retained in Git and records SHA-256 digests for the
underlying numeric punch, both binary-record exports, and formatted checkpoint.
The raw electronic records remain local benchmark/release artifacts under the
repository's scientific-corpus policy.

For the SuperFineGrid acetic-acid run, the central energy differs from the
binary checkpoint by `2.84e-14 Eh`, and the largest normal-mode gradient
difference is `4.41e-13` atomic units. The largest differences between the
three-Hessian Cartesian derivatives and checkpoint record 618 are `7.15e-11`
for cubic and `6.34e-9` for quartic derivatives in atomic units. After
applying the exact GDV force-constant threshold from checkpoint record 719,
the modal cubic and semidiagonal quartic fields agree within `2.33e-10` and
`4.41e-9` atomic units. The torsional `F1111` is `38146.258058 cm^-1` from
three Hessians versus `38146.255746 cm^-1` from the checkpoint; the resulting
fundamental is `77.235186` versus `77.2348135 cm^-1` from the formatted
checkpoint. The residual difference is `3.73e-4 cm^-1`. The cubic field
averages only the *distinct* mode directions from which a constant is obtained:
`F_iij` has two estimates, not
three. Averaging its repeated Cartesian permutations instead caused the
earlier `0.61 cm^-1` discrepancy on the soft torsion.

A request for separate-job `--gdv-step` acquisition still fails because it
cannot reproduce the same numerical Hessians exactly.

An Oracle control using three new symmetry-following Gaussian Hessians
(reference and torsional plus/minus points) shows why. All derivatives were
rotated back to the input Cartesian frame. At the same 0.01 Å sqrt(amu) step:

| Integration grid | Separate jobs: torsional F1111 (cm⁻¹) | Single `Freq=Anharm`: F1111 (cm⁻¹) | Single-job torsional fundamental, Gaussian / TRINITY (cm⁻¹) |
| --- | ---: | ---: | ---: |
| UltraFine | 59117.78 | 38089.44 | 67.199500 / 67.199515 |
| SuperFineGrid | 38227.08 | 38146.26 | 77.234800 / 77.234719 |

The larger grid reduces but does not remove the separate-job inconsistency.
Rebuilding the SuperFineGrid points from the normal mode saved by that
`Freq=Anharm` checkpoint and using its central Hessian gives
`F1111 = 38215.01 cm^-1`, compared with `38146.26 cm^-1` from its internal
stencil. The displaced Hessian traces are `7.46863228` in the separate jobs
and `7.468624` in the `Freq=Anharm` log (printed precision). A Cartesian
rotation cannot change this trace, so tensor-frame transport alone cannot
make those independently evaluated Hessians equal. Numerical equality is
therefore checked on the common-job field, while independent jobs remain a
convergence diagnostic.
The 10.04 cm⁻¹ change in the single-job torsional fundamental between grids
also shows that this soft mode is sensitive to the electronic integration
grid. These controls do not justify another separate-job stencil at this step.
The job directories and exact results are listed in
`acetic_acid/symmetry_grid_diagnostic.json` (local benchmark artifact).
The ESALC-I branch uses the versioned KeyMaker action
`trinity.esalci_gvpt2_ir_gdv_frame` (v6), which fixes this step and requires
an explicit fixed-frame declaration from the Cartesian QM provider.

The following earlier control used symmetry-disabled jobs and is retained only
as a historical diagnostic; it is not an allowed acquisition route. The
acetic-acid torsional discrepancy was first examined with
three Oracle Hessians at the reference and the two torsional displacements.
For the same `0.01 Å sqrt(amu)` step, separately reoriented points gave
`F_1111 = 59121 cm^-1`, while fixed-frame points gave `38055 cm^-1`, against
GDV's `38089 cm^-1`. The full fixed-frame acquisition then completed all 36
displaced Hessians for the 18 normal modes. The maximum cubic discrepancy is
`0.74 cm^-1`; the maximum semidiagonal quartic discrepancy is `34.60 cm^-1`
at the torsional `F_1111`. The medians are `0.00013` and `0.0028 cm^-1`,
respectively. Substituting GDV's own saved reference Hessian gives
`F_1111 = 38090 cm^-1`; this is a diagnostic, not an independent field.
The full independent comparison is saved in
`acetic_acid/fixed_frame_field_validation.json`.
With the same GDV-style resonance selection, the fixed-frame ESALC-C
fundamentals differ from GDV by at most `4.70 cm^-1` for the torsion and
`1.32 cm^-1` for the other modes. This is a residual spectral difference,
not a mismatch of the large size seen with independently reoriented points.

## Audit of equivalent derivative estimates

L717 averages all available displacement estimates of one force constant.
TRINITY retains this rule for the semidiagonal field: three Hessian displacement
directions contribute to a fully mixed cubic constant, and the two directions
contribute equally to each mixed `F_iijj`. A synthetic two-mode regression
verifies the arithmetic mean when the two estimates differ. Multi-step
refinement was removed from the acquisition. The gradients returned at the
same Hessian points provide a third estimate of each `F_i,kk` cubic constant
(a second estimate when `i = k`), and the acquisition averages these
equivalent estimates without additional electronic calculations. The
independent-field table above records the original Hessian-only run; a
complete evaluation of the final cubic mean against GDV is still needed.

The cached Hessian points also contain energies and gradients. We tested two
independent fourth-derivative estimates along every Cartesian mode, using the
same electronic points and no new QM calculation. For the acetic-acid torsion,
`F_(1,1,1,1)` is 37,682 cm⁻¹ from Hessians, 38,220 cm⁻¹ from gradients, and
38,089 cm⁻¹ in GDV. The energy-gradient estimate is 34,913 cm⁻¹; at smaller
steps it becomes unstable. Across all modes the Hessian estimate has the
smaller median error against the GDV force constants (0.63 versus 4.52 cm⁻¹
for acetic acid; 0.07 versus 3.25 cm⁻¹ for uracil). Replacing every diagonal
quartic by the mean of Hessian and gradient estimates increased the maximum
acetic-acid fundamental discrepancy from 73.48 to 107.06 cm⁻¹. Consequently
energy/gradient fourth-derivative information is retained as an acquisition
diagnostic and is not substituted for the Hessian-based quartic tensor.

Run the high-precision three-Hessian/checkpoint check from the repository root
with the package `src` directories on `PYTHONPATH`:

```text
python -m benchmarks.trinity_esalci_acetic_uracil_d3bj.punch_checkpoint_validation
```
