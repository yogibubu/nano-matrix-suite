# Pyrazine: coordinate scaling, VH/VG and FC/HT — 22 October 2026

All three requested comparisons are completed in vacuum and ALPB water.
They use the predeclared S1 n-pi* root and native analytic fields from
`../tda_vh_case_audit_20261022/`. There is no new fit, root selection or
excited-state geometry optimization.

## 1. Frozen FAST_XTB correction

The full-precision nine-coefficient v4 model is `scaling_parameters.json`.
It was fitted to ground-state MP2/def2-TZVP harmonic force fields, not to this
excited-state spectrum. The explicit, atom-ordered pyrazine graph is unchanged
between media. The existing FAST_XTB campaign primitive generator supplies
10 R, 14 A, 0 L, 12 SOOP and 16 D rows (52 primitives), with vibrational rank 24.
Its source is archived; only its exact manifest/hash function definitions
are loaded through Python AST, without importing the job-submission front end.

Native GFN2 is reconverged once at each archived S0 geometry for SCC charges
and Mayer bond orders. Those S0 descriptors are frozen and shared by both
force fields. ARCHITECT evaluates the previously selected log-linear model
and applies its existing positive congruence K' = D K D. TRINITY supplies the
Cartesian/primitive transformation. The correction is a frozen linear-tangent
curvature postprocess: F' = F + (BQ)^T (K' - K) (BQ), in the original common
mass-weighted chart. It does not claim a nonlinear internal-coordinate
Hessian transformation at a nonstationary point or derivatives of the factors.

The primitive factors range from 0.96222 to 1.07654 in vacuum and to 1.08237
in water. Both corrected fields retain 24 positive modes. Back-transform
recovery and raw symmetry are checked in `primitive_factors.json`.
Frequencies, Duschinsky matrices, quadratic shifts, zero-point differences and
analytic-HT normal-coordinate conversion are recomputed consistently. Native
geometry, electronic gap, final gradient and Cartesian dipole derivatives
are unchanged. `force_fields.npz` preserves all four force fields and Q/B.

Matched-mode RMS frequency CHANGES (not errors) are 51.68/51.27 cm^-1 for
S0/S1 in vacuum and 52.37/51.94 in water. Mean mode overlaps exceed 0.99954.
The VH origin moves upward by 0.003279/0.003416 eV. No claim of improved
experimental accuracy follows from these changes. Transfer to S1 is an
explicit local-model assumption.

## 2. Controlled VH/VG comparison

For both raw and scaled fields, VG substitutes the initial force field for
the final one through SATI's existing `pes_model='VG'` contract. The initial
field, metric, vertical energy, explicit final gradient, electronic dipole and
Cartesian dipole derivatives are otherwise identical. The relaxation shift
and ZPE are then recomputed for that approximation. Both force fields must
remain stable; no modes are deleted or changed in sign.

VG raises the native origin by 87.185 meV in vacuum and 83.321 in water.
Absolute spectra and a separate shape diagnostic are reported. The latter
subtracts each calculated 0–0 origin, without a fitted peak alignment or
intensity normalization. With C_AB = integral|rho_A-rho_B|/integral rho_A,
origin-relative native VH/VG differences are 0.230/0.194 at 0 K and
0.554/0.514 at 300 K (vacuum/water). They are model sensitivities, not errors.
The calculated solvent-origin shift changes from +3.333 meV (native VH) to
-0.531 meV (native VG); this is not an experimental solvent validation.

## 3. FC, HT and signed interference

Every TD calculation exports the three components separately. Their sum
recovers FCHT within 2.7e-20 in native density units. Native HT accounts for
1.3345/1.3354% of integrated strength at 0 K and 1.3819/1.3830% at 300 K.
The net integrated interference vanishes by the centered initial harmonic
average, but its absolute spectral area is about 5.02/5.06% at 0 K and
3.68/3.72% at 300 K. It must not be dropped from a frequency-resolved spectrum.
The raw components are not clipped. Their small negative tails are retained.

## Qualification

Eight models (raw/scaled x VH/VG x two media) were run with full harmonic
thermal populations at 0 and 300 K. For each, TD steps 0.25/0.125 fs,
4097/8193 points and the same 1024-fs window are compared. Gaussian sigma is
80 cm^-1. Maximum relative step-halving discrepancy is 4.37e-15.
Independent adaptive TI at 0 K targets 99.99% of the exact strength, with
2 million state/transition and 4 million integral budgets. All eight converge.
The maximum TI/TD integral discrepancy, 9.994e-5, equals the positive omitted
TI strength bound; TI lines are not renormalized. The new native VH spectra
are identical to the earlier qualified TD arrays. CSVs cover 2.5–5.5 eV and
retain more than 0.9999999993 of the strength; full axes are retained in NPZ.

All displayed energies retain the same previously fitted +6.545663990650025 eV
posterior n-pi* offset, with no recalibration. Absolute and origin-relative
contrasts use linear interpolation on a 2 cm^-1 grid and are reported at
appropriate precision. Peak positions use a local three-point quadratic fit
to log density. Widths, peak heights and intensities are never aligned or
rescaled between models.

These are local harmonic sensitivity and numerical-consistency calculations,
not an experiment, an excited-state calibration set or multistate dynamics.
Analytic electronic derivative qualification belongs to the unscaled fields.

## Artifacts and reproduction

- `summary.json`, `models.csv`, `components.csv`, `frequency_matches.csv`.
- `coordinate_scaling.pdf`, `vh_vg.pdf`, `fc_ht_components.pdf` and PNGs.
- `{vacuum,water}/{raw_VH,scaled_VH,raw_VG,scaled_VG}/`: models, independent
  TI/TD diagnostics, sticks, normal frequencies, Duschinsky and component CSVs.
- `scale_fields.py` uses the same transformation implementation as the original
  FAST_XTB calibration. It is run in a separate Python process from `run.py`,
  which uses the existing TRINITY/SATI harmonic spectral implementation.
- `scaling_source_hashes.json` and `loaded_source_hashes.json` pin both sets
  of loaded MATRIX sources and the native extension. TI checkpoints remain
  runtime caches on Oracle and are not needed for a fresh calculation.

Oracle run root: `/example/compute-workspace/MATRIX-runs/tda-vh-vacuum-water-20261022-v1`.
Use `/example/compute-workspace/.venvs/matrix/bin/python`, OMP/OPENBLAS at one thread and 8 SATI
workers. For each environment run `scale_fields.py --environment ...`, then
`run.py --environment ...` with SATI_SOURCE set to the existing
`/example/compute-workspace/Documents/git/software/nano-MATRIX-lock-rovib-v01` checkout.
Run `analyze.py` locally with NumPy, SciPy and Matplotlib for the report and
figures. The input analytic force fields come from the archived first report;
no finite-difference Hessian enters the spectra.
