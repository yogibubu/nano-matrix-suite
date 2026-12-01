# Local closed-shell sTDA scaling

This benchmark isolates the asymptotic cost of the local MATRIX closed-shell
sTDA implementation at fixed local chemical environment.  It replicates the
38-atom n-dodecane geometry at a separation of 60 angstrom and uses 6-bohr
excitation and coupling domains.  Replication therefore increases the system
size without increasing the number of neighbours seen by an atom.

Run it from the repository root after installing `matrix-gfn2`:

```console
python benchmarks/stda_linear_scaling/benchmark.py
python benchmarks/stda_linear_scaling/plot.py
```

`results.json` records the raw timings and graph sizes.  The checked-in run
gives a fitted sTDA wall-time exponent of 0.993 from 38 to 304 atoms; both the
configuration count and pair-packed operator nonzero count are exactly
extensive under replication.

This protocol verifies algorithmic scaling.  It is not a chemical-accuracy
benchmark for connected molecules.  Accuracy is tested separately against the
canonical, Grimme-compatible closed-shell implementation.  Local calculations
also carry a fail-closed screening certificate: solver convergence alone does
not qualify a result when configurations were omitted or the conservative
projector/coupling bound exceeds the requested tolerance.
