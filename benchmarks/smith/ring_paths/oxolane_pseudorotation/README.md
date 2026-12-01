# Oxolane five-ring pseudorotation

This benchmark deliberately replaces the highly symmetric cyclohexane test by
a chemically labelled five-membered ring, oxolane (tetrahydrofuran).  ORACLE
finds two, rather than ten, admissible automorphisms for its O--(CH2)4 cycle:
the identity and the reflection that fixes O and exchanges the two equivalent
paths away from it.  The maps are read from `[AUTOMORPHISMS]` in the frozen
`#TOPOLOGY` contract; the benchmark does not reconstruct a private graph.

For a five-membered ring SMITH generates two RPck coordinates.  Starting from
the GFN2-xTB minimum, `run_benchmark.py` follows a full pseudorotation at fixed
amplitude in the local metric `(B B^T)^-1`.  Nine targets include both phase
zero and the identical closing target at 360 degrees.  The construction does
not use molecule-specific conformer names or assume rotational symmetry.

Run from the repository root with all package `src` directories on
`PYTHONPATH`:

```bash
MATRIX_SRC_DIRS=(packages/*/src)
PYTHONPATH="${(j.:.)MATRIX_SRC_DIRS}" \
  python benchmarks/smith/ring_paths/oxolane_pseudorotation/run_benchmark.py
```

The compact checked results are in `results/gfn2xtb`.  All 18 GFN2-xTB
evaluations completed.  Both charts close numerically and remain well
conditioned; the Frisch-height chart gives the lower worst condition number
(1.11 versus 1.50) and reproduces the reflection-related pairs to numerical
precision in this vertical screening.  The maximum vertical range is about
1.26 kcal mol-1.  These are coordinate diagnostics and preliminary xTB
energetics, not a definitive conformational barrier.

