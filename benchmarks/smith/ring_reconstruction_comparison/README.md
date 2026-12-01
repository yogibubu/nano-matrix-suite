# Direct comparison with the ring reconstruction algorithm

This benchmark reproduces the 11 cyclooctane crown-to-BB and crown-to-chair
targets reported in Table III of Lema-Saavedra and Fernandez-Ramos,
*J. Chem. Phys.* **164**, 074109 (2026), DOI `10.1063/5.0315467`.

The published RRA angle deviations are transcribed explicitly in
`run_comparison.py`. MATRIX enforces the same Cremer-Pople targets and the
same 1.530 A reference bond lengths directly in Cartesian constraint space,
while minimizing the squared change of all eight ring valence angles. Run:

```bash
python benchmarks/smith/ring_reconstruction_comparison/run_comparison.py
```

The CSV records the published and reproduced angle metrics, CP residuals,
bond-length errors, convergence and electronic-structure-independent function
evaluations. This benchmark does not reinterpret the published values and does
not claim that RRA supplied analytic derivatives; it tests only the common
CP-to-3D reconstruction task.

The same executable also applies the arbitrary-$N$ implementation to five
cyclohexene targets.  That test uses the unequal reference bond lengths and
larger valence-angle weights at the two $sp^2$ centers; it therefore checks
the general per-bond/per-angle formulation without pretending that a second
set of published RRA numbers exists.  Outputs are written to `results/`:

- `cyclooctane_table_iii.csv`: direct point-by-point external comparison;
- `cyclohexene_rigid_bond.csv`: unequal/rigid-bond capability check;
- `geometries.json`: reference and reconstructed cyclooctane geometries;
- `summary.json`: frozen aggregate residuals and pass counts.
