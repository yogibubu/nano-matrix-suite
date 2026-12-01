# Water residual refit and independent LCB25-SE assessment

## Main finding and scope correction

The experimental-reference comparison must use **equilibrium semiexperimental
geometries**, not proximity to GFN-FF as a proxy for accuracy. LCB25's explicitly
labelled SE water structure gives O-H = **0.95726390 Angstrom** and H-O-H =
**104.53489274 degrees**, as calculated from its six-decimal XYZ coordinates.
These extra digits describe the coordinate conversion, not experimental error
bars: the XYZ does not provide uncertainties.

The water input used in this pilot is a **generic ZAFF seed**, with MM3-derived
Morse stretching priors and a GAFF-derived bending prior. It is NOT an artifact
of the intended ZAFF fit to semiexperimental geometries. Its isolated bonded
parameters r0 approximately 0.96431 Angstrom and theta0 approximately 108.888
degrees already differ from LCB25-SE. The following exploratory fits preserve
that seed surface, not the semiexperimental geometry. They cannot establish
the accuracy of the semiexperimentally parameterized ZAFF library.

## Implemented experiment

`matrix_architect.electrostatic_refit` provides offline scalar-family residual
fitting. For every scan the target is the reference energy minus the complete
ZAFF electrostatics and all other fixed terms. The same subtraction is applied
to analytic coordinate gradients. Relative energies are anchored separately
for each scan, avoiding repeated electrostatic constant offsets. Original
libraries and parameter artifacts are not overwritten.

The water pilot performs, in sequence:

1. One shared O-H Exp-PE stretching fit to independent scans of both bonds.
2. A separate fit of the existing BO-damped angle function, with the fitted
   stretches held fixed. Bond-order switch functions are preserved.
3. Validation on unseen pure and mixed distortions, analytic local curvatures,
   and free optimization through the ARCHITECT/SMITH/LINK direct SONIC path.

Because the seed's stretches are Morse, the experiment includes an explicit
Morse-to-Exp-PE conversion control without electrostatics. It must not be
described as an original-Exp-PE-to-new-Exp-PE molecular test. The fit algebra
is separately tested on a synthetic exact Exp-PE reference. No missing-family
GFN-FF fitting case has yet been run.

The compensated fits retain **all** original Gaussian + variational QEq/SQE
electrostatics, including 1-2/1-3 pairs and charge response. The exclusions from
the preceding diagnostic are not active. The reference surface contains the
original bonded terms and original nonbonded Exp-PE, without electrostatics.
Electrostatics, nonbonded Exp-PE parameters and their cutoffs are not refitted.

Two radial training ranges are retained: +/-0.10 Angstrom and a near-minimum
range of +/-0.04 Angstrom, each with 15 points per bond. Bending uses 17 points
over +/-12 degrees. Three distinct initial parameter guesses converge to the
same radial fit, with no active parameter bounds. The least-squares Jacobian
has a weak parameter direction, especially for the narrow scans, so the well
depth and shape parameters are not qualified for transfer or dissociation.

## Minima from three independent starting structures

All 18 optimizations in the six-model experiment converge. Representative
mild-start values are below; the other two starts give the same respective
minima to the optimization precision.

| Model | Mean O-H (Angstrom) | H-O-H (degrees) |
|---|---:|---:|
| LCB25-SE independent reference | 0.957264 | 104.5349 |
| Original seed without electrostatics | 0.962856 | 108.9081 |
| Original seed with electrostatics | 0.937372 | 114.8630 |
| Conversion control, +/-0.10 A | 0.954228 | 108.9108 |
| Compensated fit, +/-0.10 A | 0.957703 | 108.7500 |
| Conversion control, +/-0.04 A | 0.961321 | 108.9086 |
| Compensated fit, +/-0.04 A | 0.963497 | 108.8411 |
| GFN-FF, previous unchanged pilot | 0.970828 | 106.1317 |

Relative to LCB25-SE, the narrow compensated fit has mean bond error
+0.006234 Angstrom and angle error +4.3063 degrees; GFN-FF has +0.013564
Angstrom and +1.5968 degrees. Thus the fitted seed is closer for the bond
lengths but worse for the angle. Neither this one molecule nor the fitted
seed justifies a global ranking of ZAFF and GFN-FF. The broad fit's small
bond error against SE is not evidence of correct reference provenance.

## Out-of-sample and curvature checks

Validation energies below refer to the **seed surface**, not to measured
energies. LCB25 XYZ geometries do not define displaced energies or Hessians.

| Fit | Mixed validation energy RMSE (kcal/mol) | Wider stress RMSE (kcal/mol) |
|---|---:|---:|
| Broad conversion control | 0.457 | 4.094 |
| Broad compensated fit | 0.353 | 3.408 |
| Narrow conversion control | 0.526 | 6.764 |
| Narrow compensated fit | 0.664 | 5.517 |

Mixed validation comprises 40 fixed-seed random points within +/-0.10 A and
+/-12 degrees, not used for fitting. Wider stress validation comprises 20
points within +/-0.20 A and +/-25 degrees. Pure-scan holdouts are also retained.
Narrowing the fit improves the seed minimum and diagonal curvatures but does
not improve the wider surface; these limitations must not be hidden by quoting
only equilibrium geometries.

At the seed's bonded reference geometry, the narrow compensated fit differs
from the original nonelectrostatic diagonal curvatures by approximately
-1.32%, -1.34% and -0.27%. Mixed second derivatives are not recovered by the
separate scalar fits: H(r1,theta) changes from about +0.00061 to -0.02424
Eh/(Angstrom rad), and H(r1,r2) from +0.00095 to +0.02890 Eh/Angstrom^2.
This identifies remaining coupling errors; no extra coupling term was fitted.

Analytic local curvatures agree with Cartesian/physical-coordinate finite
differences to below 3e-9 in the reported units. SONIC energy and gradients
agree with the independent physical-coordinate evaluation to roundoff, and
analytic SONIC Hessian-vector checks are below 4e-11. Initial optimization
curvatures are analytic bonded-model curvatures, not finite differences of
molecular gradients. The optimizer is a small BFGS qualification driver using
the direct SONIC objective, not a production performance comparison. Its
1e-8 active-gradient tolerance differs from the older GFN-FF geometry-seed
pilot; no iteration-count efficiency comparison is made between them.

## Reproducibility

Calculations ran on ORACLE only, at one OMP/OpenBLAS/MKL thread, with an
additional threadpoolctl limit. The isolated source snapshot is
`/example/compute-workspace/fast_scratch/zaff-refit.0mBX3x`. No production remote checkout,
force-field library, or manuscript was changed; no commit/synchronization
was performed in this task.

Results and fitted candidate parameters:

- `benchmarks/zaff/water_refit_20260911/oracle.json`: the second, curvature-checked
  run before adding the independent SE assessment.
- `benchmarks/zaff/water_refit_20260911/oracle-lcb25-se.json`: the repeated run
  with explicit SE comparison and source hashes.
- `benchmarks/zaff/water_refit_20260911/lcb25-se-water.xyz`: the unchanged SE
  water coordinates, SHA256
  `31530d422d24de14cac8364db283bf7a69d5f8780e61290640dbe60afc5fb6d6`.

The original water input is unchanged, SHA256
`70d4f119457364bf8204a733f69c74f8dcf3d76b66eb7a19636dbc3d966867fa`.
SE was downloaded using the existing manifest-managed LCB25 resolver into
an isolated cache, with no PCS2 fallback. The SE archive contains 111
manifest-resolved geometries, archive SHA256
`e1e84b086c0c2cee320978670badbc8eaf7c2859e28f8bef6df3f75c02f326b2`.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python \
  tools/benchmarks/refit_water_electrostatics.py \
  --input benchmarks/zaff/adaptive_water_20260911/input.json \
  --output /path/to/new-results.json \
  --semiexperimental-root /path/to/manifest-managed-lcb25-cache \
  --gfnff-reference benchmarks/zaff/water_exclusions_20260911/oracle.json
```

Thirty selected local tests pass, including four new fitting/reference tests;
the original three fitting tests also pass on ORACLE. Ruff and diff checks
pass. The raw outputs remain exploratory, not promoted force-field records.

## Reference interpretation and next calibration decision

The equilibrium SE target takes precedence over GFN-FF where available.
However, the original GFN-FF paper explicitly describes a fit to **B97-3c
equilibrium geometries and frequencies**, alongside theoretical noncovalent
energies. Its geometry differences cannot generally be attributed to
vibrational averaging. See the Method section on printed page 15666 of
[Spicher and Grimme, 2020](https://d-nb.info/1259754405/34).

The [LCB25 source](https://www.skies-village.it/WebTools/Databases/LCB25/index.html)
distinguishes SE from PCS2 and HPCS2. The code now preserves that distinction
in the comparison. A genuine semiexperimental ZAFF calibration must next
use the SE equilibrium geometry as its target and identify the appropriate
source for curvatures and displaced energies. The generic MM3/GAFF seed
must not silently stand in for a previously validated SE-fitted library.
