# Molecular closed-shell sTDA comparison with Grimme std2

The campaign exports one resident MATRIX-GFN2 `wfn.xtb` and gives that exact
file to both MATRIX sTDA and Grimme `std2` 2.0 (`stda -xtb -e 20`).  This
removes ground-state and file-conversion differences from the comparison.

The first molecular series comprises closed-shell n-alkanes.  Open-shell
spin-flip validation is a separate campaign and is not mixed into these data.
Energies, wall times and the exact std2 source revision are recorded.

The MATRIX timing is accepted only from the compiled resident backend.  Small
selected spaces use vendor LAPACK; spaces of at least 150 configurations use
the native block-Davidson solver.  The benchmark aborts rather than silently
falling back to Python.

```bash
python benchmarks/sf_tda_grimme_molecular/benchmark.py --repeats 5
```
