# Trans-formic acid: matched ESALC-I and ESALC-C GVPT2/IR

`compare.py` acquires the same B3LYP/6-31+G(d) electronic surface in
nine curvilinear internal coordinates and nine Eckart-aligned Cartesian
normal coordinates. The optimized reference is read from the local
`reference/reference.fchk`; the Gaussian input and output are kept
locally and are not distributed with the benchmark. The method and
optimized reference data are recorded in `comparison.json`.
The modal step is 0.16
in dimensionless normal coordinates. Only reference and plus/minus
single-mode Hessians and analytic dipole Jacobians are used.

The run needs `gdv` and `formchk` on `PATH` and the nano-MATRIX packages
importable. From the monorepo root:

```sh
python3 -m benchmarks.trinity_esalci_hcooh_gdv.compare
```

`comparison.json` records the nine harmonic frequencies, fundamental
frequencies, harmonic and anharmonic IR intensities, accepted resonances,
and the Fermi-polyad coordinate-gauge diagnostic. There are 37 unique
electronic points. Point caches are retained locally for restart and are
ignored by Git.

The harmonic frequencies agree within 2.16e-9 cm-1. The largest raw
fundamental difference is 3.156 cm-1 for mode 5 in a 5/6/19 Fermi
polyad. Transporting the curvilinear polyad coupling to the Cartesian
gauge reduces the maximum eigenvalue difference in that polyad to
0.202 cm-1. The largest raw anharmonic IR difference is 1.770 km/mol.
