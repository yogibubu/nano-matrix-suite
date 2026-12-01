# Molecular ZAFF qualification: first water pilot

## Outcome

The new direct SONIC path reproduces the **same** ZAFF surface as its
Cartesian reference, including Gaussian electrostatics and the variational
QEq/SQE correction. However, this initial ZAFF parameterization is **not
yet qualified as physically comparable to GFN-FF**: water bond lengths and
the bond angle differ appreciably. Numerical convergence is not a validation
of force-field accuracy. GFN-FF itself is a comparator here, not a QM truth.

Both machines completed all nine runs (18 total) with identical iteration
counts. Maximum corresponding final Cartesian difference between hosts was
1.4e-15 Angstrom. No topology or parameter updates occurred during a run.

## Reproducibility and scope

- Code: `c91a7ced59` (also contains the other task's composite restart changes).
- Driver: `tools/benchmarks/qualify_adaptive_water.py`.
- Shared input SHA256:
  `70d4f119457364bf8204a733f69c74f8dcf3d76b66eb7a19636dbc3d966867fa`.
- Inputs and raw outputs: `benchmarks/zaff/adaptive_water_20260911/`.
- ORACLE scratch: `/example/compute-workspace/fast_scratch/adaptive-molecular.0si6H1/`.
- MAC-STUDIO scratch: `/tmp/adaptive-molecular.1hbJP1/`.
- `results-v2.json` is the qualified result on each host; the original
  `results.json` retains the rejected adapter run for audit.
- OMP/OpenBLAS/MKL limits: one thread. ORACLE exposed two one-thread BLAS
  pools; the Mac library did not expose a pool to threadpoolctl. Environment
  limits and the runtime limiter were applied on both hosts.

This is a small **real molecule**, not a replicated kernel workload. Three
initial water geometries have asymmetric stretching and angle perturbations.
The explicitly declared molecular-plane Cs symmetry retains all three A'
vibrations; overall translations and rotations are removed. The qualification
driver uses LINK's matrix-free SYCART and L-BFGS components and the new SONIC
objective. It is not the production optimizer dispatcher or an automatic
topology-changing simulation. No GFN-FF/SONIC route was used.

The stopping rule is the existing geometry-seed role for every run:
projected Cartesian gradient L2 <= 1e-3 Eh/bohr, non-increasing energy and
absolute last energy change <= 5e-6 Eh. The same projected Cartesian metric
is used for both coordinate representations. These are not tight stationary
point/frequency qualification thresholds. No numerical gradients are used
for the initial Hessian: GFN-FF supplies its model curvatures, and ZAFF uses
the existing Morse and angle model curvatures.

## Coordinate and adapter validation

The first attempted test exposed a units error in the **benchmark adapter**,
not a failure of the implicit inverse. The compiled seed stores an exponent
`alpha*(r-r0)` with alpha in Angstrom^-1, whereas `MorsePotential` uses
`beta*(r/r0-1)` with dimensionless beta. The correct conversion is
`beta=alpha*r0`; the shifted Morse minimum is also compensated by the sum
of well depths. The adapter was corrected in `c91a7ced59`; no potential
parameters or convergence tolerances were changed to obtain agreement.

At nonstationary probe points, after this correction:

- maximum total-energy discrepancy vs Cartesian reference: 2.8e-17 Eh;
- maximum active-coordinate gradient discrepancy: 2.8e-16;
- maximum Hessian-vector discrepancy vs central gradient differences:
  2.0e-11 in the declared natural-coordinate units.

These checks include the full QEq/SQE response, not frozen charges, and the
curvature of the inverse geometry map. Both ZAFF representations reach the
same minimum within their shared stopping tolerances.

## Optimization counts and pilot timings

Iteration counts are identical on ORACLE and MAC-STUDIO:

| Initial geometry | GFN-FF/SYCART | ZAFF/SYCART reference | ZAFF/SONIC |
|---|---:|---:|---:|
| Mild deformation | 6 | 5 | 4 |
| Stretched | 6 | 5 | 5 |
| Asymmetric | 7 | 7 | 6 |

Only the two ZAFF columns compare representations of the same PES.
Numbers across GFN-FF and ZAFF cannot establish an optimizer advantage.

The following are optimization-loop times in milliseconds, excluding setup,
imports and the prior derivative qualification. They are single pilot runs,
not statistically qualified large-system performance measurements.

| Route | ORACLE, three starts | MAC-STUDIO, three starts |
|---|---|---|
| GFN-FF/SYCART | 12.0, 10.8, 12.3 | 5.4, 4.8, 5.5 |
| ZAFF/SYCART reference | 13.5, 13.2, 18.0 | 5.9, 5.9, 8.0 |
| ZAFF/SONIC | 37.1, 49.2, 57.7 | 17.7, 23.4, 27.5 |

SONIC reduces or matches the iteration count in this pilot but retains
substantial inverse-map overhead. No end-to-end speedup is claimed.

## Physical comparison

Representative final geometry from the mildly deformed start:

| Field | O-H distances (Angstrom) | H-O-H angle (degrees) |
|---|---|---:|
| GFN-FF | 0.97090, 0.97076 | 106.132 |
| ZAFF Cartesian reference | 0.93743, 0.93732 | 114.863 |
| ZAFF direct SONIC | 0.93754, 0.93730 | 114.856 |

Thus ZAFF differs from GFN-FF by about 0.033 Angstrom in O-H and 8.7 degrees
in angle. The other two starts confirm the same respective minima. Absolute
energies are not compared between fields because their zeros differ.

The ZAFF bonded reference values themselves are r0=0.96431 Angstrom and
theta0=108.888 degrees. Nonbonded forces shift the minimum away from these
values; the discrepancy is therefore not resolved simply by inspecting the
isolated bonded equilibrium parameters. At the converged Cartesian ZAFF
minimum, physical primitive gradients for `(r1,r2,theta)` are approximately

```
bonded:     (-0.051890, -0.052109, +0.019248)
nonbonded:  (+0.051886, +0.052108, -0.019248)
```

The nonbonded gradient separates into approximately

```
Gaussian baseline: (+0.044315, +0.044476, -0.017855)
QEq/SQE correction:(+0.005125, +0.005186, -0.001348)
Exp-PE:            (+0.002446, +0.002446, -0.000046)
```

The Gaussian baseline dominates this force balance; QEq/SQE adds a smaller
contribution. This diagnostic does not justify deleting either interaction
or changing the chosen functional forms without a parameterization study.

Units are Eh/Angstrom for stretches and Eh/radian for angle. They cancel at
the actual minimum. This establishes that the **combined bonded/nonbonded
parameterization** needs physical validation; it is not an artifact of the
SONIC optimizer or a machine-dependent numerical error. No parameters were
refitted in this task.

## Required next qualification

Before claiming general force-field quality, expand to chemically diverse
well-defined topologies: alkanes and multiple torsions, cyclic/puckering
systems, heteroatoms and hydrogen/halogen-bonded complexes. Check equilibrium
geometries, relative conformer energies, barriers, local curvatures, and
dissociation behavior. Use the existing libxtb backend only as an explicit
reference where a complete internal GFN-FF artifact is unavailable, never
as an undisclosed production fallback. Unknown ZAFF family coverage must
remain a reported limitation, not be replaced by a generic harmonic model.
If field parameters are subsequently trained against GFN-FF or QM, keep
independent validation geometries separate from the fitting set.
