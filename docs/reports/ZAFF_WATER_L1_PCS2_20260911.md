# H2O L1/PCS2 qualification on MAC-STUDIO

## Scope and result

The requested Hessian calculation completed. The full physical force-field
qualification **failed**: the current compiler reports stationarity, but the
native fitted Morse/cosine functions with their retained couplings and the
complete explicit nonbonded field do not have exactly zero gradient at PCS2.
No resulting field has been promoted into the production reference library.

The latest reference policy is PCS2, not SE. Once the reference corpus is
parameterized, new molecules obtain parameters by synthon interpolation without
fresh electronic-structure calculations or molecule-specific refits. The earlier
SE Hessian is a separate superseded control, not used in these results.

## QM and population reference

- Host: MAC-STUDIO, Apple arm64; Gaussian DV J.32+; one thread, 2 GB requested memory.
- L1: conventional frozen-core MP2/may-cc-pVTZ, analytic frequency calculation,
  no geometry optimization. The resident JSON basis is expanded as Gaussian Gen
  input with spherical 5D/7F functions; expected and realized basis count: 62.
- Geometry: `data/lcb26/geometries/PCS2/water.xyz`, SHA256
  `c24a0e8663f9d6190f0658d903b1ad32e0e3b6a1685059c709c92779cea29005`.
- Fixed population donor: `data/lcb26/enriched/PCS2/water.cm5_mayer.json`, SHA256
  `e6c4087432e3c3e03e51325f20e5c7f81476a9956b21cefd45a2d91533fb46f2`.
  This is the unified LCB26 PCS2 record incorporating former LCB25 data, not a
  newly computed population. Its Cartesian geometry matches the QM input.
- Donor electronic level: PBE0/def2-TZVP, APOC CM5/Mayer. Charges in H/O/H order:
  approximately `(+0.33700339809, -0.67400679618, +0.33700339809)`.
  Both O-H Mayer orders are approximately 0.90858366988; the full Mayer matrix,
  including the small H-H entry, is supplied with explicit one-based indices.
- Printed Gaussian harmonic frequencies at PCS2: 1630.9596, 3875.2461 and
  4002.8751 cm^-1. These are L1 curvatures at a PCS2 structure, not an assertion
  that PCS2 is stationary on the MP2 potential.

ORACLE rotates/translates the reference into its canonical Cartesian frame.
The adapter checks rigid congruence and uses the existing Kabsch/derivative
transport functions to rotate **both** gradient and Hessian. No geometry change
or Hessian substitution is hidden in the frame conversion.

The isolated calculation directory is
`/example/local-workspace/fast_scratch/zaff-water-l1-pcs2.rxmJ5d` on MAC-STUDIO.
The corresponding local raw artifacts are in
`benchmarks/zaff/water_l1_pcs2_20260911/`.

## Existing ARCHITECT path

The benchmark calls `build_zaff_force_field` with the SONIC chart, explicit
CM5/Mayer data, charge optimization disabled, nonbonded-parameter optimization
disabled, one worker, and exact/hybrid coupling policies separately. Gaussian
all-pair electrostatics and the existing damped Exp-PE nonbonded model remain
fixed, without electrostatic 1-2/1-3 exclusions. No QEq response is introduced
into this fixed-CM5 reference qualification.

Important representation detail: the existing compiler's SONIC chart preserves
the individual bond stretches. In this water calculation the three coordinates
are the two O-H distances and the H-O-H angle, not symmetric/antisymmetric
stretch combinations. One shared Morse type covers the equivalent O-H bonds;
their coupling is explicit. Selecting `coordinate_chart="sonic"` does not
remove that stretch-preservation rule.

| Policy | Zoom | Harmonic scalars | Couplings | Relative projected-Hessian eigenvalue error |
| --- | --- | ---: | ---: | ---: |
| Exact retained values | H0 | 4 | 1 | 4.32665% |
| Exact retained values | H1/H2/H3 | 6 | 3 | approximately 1.0e-15 |
| Protected core / fitted weak tail | H0 | 4 | 1 | 3.87760% |
| Protected core / fitted weak tail | H1/H2/H3 | 6 | 3 | 0.0127092% |

These are harmonic representation audits. They do **not** establish correct
stationarity of the separately realized nonlinear functional parameters.

## Independent physical check and diagnosed cause

The benchmark separately evaluates the existing fitted native Morse/cosine
functions, their retained cross terms, Gaussian electrostatics and nonbonded
Exp-PE. Gradients agree with the existing native PIC gradient evaluator.
The Hessian is analytic, including the coordinate-curvature term B'; finite
differences are used only for independent derivative validation.

- Compiler-reported maximum residual: 1.38e-11 hartree/angstrom.
- Actual complete physical gradient maximum: **1.3969117e-4 hartree/bohr**.
- Physical projected-Hessian Frobenius error: **1.25855%**.
- E-to-G finite-difference maximum discrepancy: 1.16e-11.
- G-to-H finite-difference maximum discrepancy: 3.66e-11.

The stationarity defect is localized to coupling centers. In
`matrix_chem.primitive_force_field._evaluate_functional_equilibrium_fit`,
the residual check uses the centers of the preliminary coupled harmonic fit.
The eventual native field uses the effective centers of the newly generated
Morse/cosine functions. They differ:

| Center | Preliminary harmonic | Effective physical |
| --- | ---: | ---: |
| O-H R0 / angstrom | 0.9765193701 | 0.9776695203 |
| H-O-H theta0 / radian | 1.6849684691 | 1.6915666004 |

With `Koff` the retained off-diagonal matrix, the predicted extra gradient is
`B.T @ Koff @ (q0_harmonic - q0_physical)` (with the appropriate length-unit
conversion). This accounts for the observed physical residual to
**7.31e-12 hartree/bohr**. Thus the discrepancy is not a numerical derivative
error and not caused by a different electrostatic model between the fit and
this evaluation.

Three perturbed-start optimizations of the physical control converge in 9, 10,
and 11 iterations, but to a displaced minimum: both O-H distances shift by
about 0.000109074 angstrom and the angle by 0.000655718 radian. Optimizer
convergence therefore does not satisfy the requested PCS2 stationarity gate.

## Final ZAFF frequencies after equilibrium correction

Using the exact retained-coupling H3 ZAFF Hessian (the Hessian used in the
fit), the three vibrational frequencies at PCS2 are 1630.96, 3875.24 and
4001.03 cm⁻¹. The MP2/may-cc-pVTZ reference frequencies are 1630.96, 3875.25
and 4002.88 cm⁻¹. The signed differences (ZAFF−QM) are −0.00, −0.01 and
−1.85 cm⁻¹; RMS error 1.06 cm⁻¹.

A Cartesian ZAFF optimization started from PCS2 converges immediately (zero
steps, zero RMS displacement, gradient below machine precision), as expected
after the corrected stationarity fit. Frequencies recomputed at that optimized
geometry are unchanged.

The previously quoted 1558.97 cm⁻¹ value came from the separate hybrid physical
control Hessian, not from the fitted exact H3 Hessian, and was therefore not a
valid fit comparison.

The corrected production compiler now enforces this force balance iteratively.
The qualification record reports `qualification_pass=true`; the native
physical Hessian consistency remains a separate diagnostic.

## Reproduction

Local input preparation (no QM calculation on the laptop):

```
python tools/benchmarks/qualify_water_l1_architect.py --prepare \
  --output benchmarks/zaff/water_l1_pcs2_20260911
```

On MAC-STUDIO, in the isolated directory, run the generated Gaussian input and
`formchk`, then:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python qualify_water_l1_architect.py --qualify --output .
```

The two input-preparation regressions pass locally; they check PCS2/population
geometry consistency, the no-optimization L1 request, thread count and faithful
expansion of every nonzero contraction of the resident may basis. Ruff passes.
