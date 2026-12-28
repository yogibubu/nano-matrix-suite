# DEGAUSS-derived rigid water for microsolvation

Reference: Z. Huang, Y. Duan, X. Wu and R. Luo, *DEGAUSS-3p: A Three-Site Water Model from Soft Gaussian-Charge Electrostatics and a Rare-Gas-Informed Double-Exponential Potential*, J. Chem. Theory Comput. (2026), https://doi.org/10.1021/acs.jctc.6c01678.

This is an explicitly selected solvent for SENTINEL exploration and CYPHER analysis. It does not replace ZAFF0 parameters. An independently supplied ZAFF0 solute can be combined with rigid waters. Published geometry, charges and Gaussian widths are retained. Only intermolecular O–O short-range interactions are translated to the existing undamped Exp-PE form; water hydrogens carry no van der Waals term.

The Gaussian widths are Cartesian standard deviations, with pair kernel `erf(r/sqrt(2*(sigma_i**2+sigma_j**2)))/r`. Intramolecular water electrostatics is excluded as a constant rigid self energy. All intermolecular Gaussian pairs are retained. This permits charge penetration with the same electrostatic convention as ZAFF.

## Fit qualification

The published well depth 0.18072478 kcal/mol and minimum distance 3.5134888 Å are fixed. The fitted Exp-PE shape parameter is 13.8143233689. Training uses 400 distances over `0.8 <= r/rmin <= 5`, minimizing weighted energy and force residuals. The 399 interleaved distances do not enter the fit:

| Quantity | RMS | Maximum |
| --- | ---: | ---: |
| Energy / kcal mol⁻¹ | 0.00125454 | 0.00993460 |
| Force / kcal mol⁻¹ Å⁻¹ | 0.0175681 | 0.270088 |

Position and depth of the minimum are exact. Curvature changes from 1.2281071 to 1.2797946 kcal mol⁻¹ Å⁻² (+4.21%). The largest residuals occur on the inner repulsive wall. The report `degauss_exppe_fit.json` retains source parameters and comparison curves. This qualifies the pair translation, not the bulk-water predictions of the source model. The implementation is for finite clusters; periodic IPS/PME behavior is not inferred.

## Shared interfaces

```python
from matrix_zaff.rigid_water import rigid_water_model, RigidWaterMicrosolvation
from matrix_sentinel import evaluate_rigid_water_population

water = rigid_water_model('degauss-3p-exppe')
# poses: (population, water_count, 6), translations in bohr, rotation vectors in radians
scores = evaluate_rigid_water_population(poses, workers=2,
    water_model='degauss-3p-exppe', semiaxes_angstrom=(12., 13., 14.))
# Cartesian coordinates: solute first, then O,H,H for each water; energy in hartree
runtime = RigidWaterMicrosolvation(water_count=2,
    semiaxes_angstrom=(12., 13., 14.))
energy, gradient = runtime.energy_gradient(coordinates_bohr)
```

The wall is exactly the existing TIP3P-FB oxygen confinement, with its original parameters. It is optional. Exp-PE pairs use the existing smooth quintic cutoff from 10 to 12 Å; Gaussian electrostatics is not cut off. Analytic gradients include the cutoff product rule. SENTINEL workers own separate mutable neighbor lists.

For a supplied `solute_model`, the solute evaluator is reused once, without counting its Gaussian self interaction twice. Cross electrostatics uses reference solute charges and widths; internal solute charge response remains in the solute evaluator. Default cross Exp-PE parameters use geometric well depths, additive half-radii and arithmetic shape parameters; explicit `solute_oxygen_pairs` can override them. These cross parameters are a mixing prescription, not a published DEGAUSS solute calibration.

CYPHER reads the same charges instead of requiring manually duplicated values:

```
matrix-cypher rigid-solvent waters.npz analysis.npz --water-model degauss-3p-exppe
```

The archive contains `frames_angstrom` with shape `(frames, waters, 3, 3)` and `axes_angstrom`.

## Reproduction

On a compute host, with monorepo packages available:

```
python tools/benchmarks/fit_degauss_exppe.py --record packages/matrix-zaff/src/matrix_zaff/data/degauss_3p_exppe.json --output fit_report.json
python -m pytest tests/test_degauss_rigid_water.py
```
