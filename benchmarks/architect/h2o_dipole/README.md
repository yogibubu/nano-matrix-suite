# H2O dipole surface and TRINITY IR intensities

This compact end-to-end benchmark uses the Gaussian formatted checkpoint at
`tests/fixtures/gf/h2o.fchk`. It contains the equilibrium dipole, its Cartesian
first derivatives, the harmonic normal modes and Gaussian IR intensities.

ARCHITECT transforms the Cartesian derivatives to mass-normalized normal
coordinates and constructs a common three-component linear dipole surface from
the equilibrium and central `+/-0.02` displacements. Numerical components below
`1e-10` are symmetry-forbidden and are imposed as exact zero coefficients. For
this orientation of C2v water, eight of the twelve surface coefficients vanish
exactly.

TRINITY then contracts the fitted property derivatives and writes the harmonic
IR intensities. The three values reproduce the independent FCHK references to
better than `1e-6 km mol-1`.

Run from the MATRIX repository root:

```bash
matrix trinity ir-from-fchk tests/fixtures/gf/h2o.fchk \
  --output benchmarks/architect/h2o_dipole/h2o.ir.json \
  --surface-output benchmarks/architect/h2o_dipole/h2o.dipole-surface.json
```

The permanent regression is
`tests/test_matrix_trinity_property_spectroscopy.py`; generated JSON files are
audit products and need not be committed.
