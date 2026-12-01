# Methylamine non-Abelian benchmark

This benchmark exercises coupled methyl torsion and amino-group wagging without
supplying a molecular-group name to LOCK. ORACLE completes the finite
permutation--inversion group from isotope-preserving graph automorphisms that
are certified on the full labelled Cartesian grid. LOCK derives the character
table from the resulting class algebra, including multidimensional irreducible
representations and nuclear-spin statistical weights.

The public JPL species-31008 project provides 1932 assigned experimental
transitions through `J=36`, an eight-state torsion--wagging model with 356
parameters, and a separate catalog of predictions. The two roles are kept
distinct. The catalog is not treated as experimental fit input.

Verify the frozen checksums and regenerate the intake audit with:

```sh
python examples/lock/methylamine_g12/import_jpl.py
```

For an offline run, place `c031008.par`, `c031008.lin`, and `c031008.cat` in one
directory and add `--source-dir DIRECTORY`. The audit verifies complete native
matrix coverage, including the state-dependent CALPGM Fourier factors in the
rotational K basis. Its `native_spectral_equivalence_established` field remains
false until the 1932 assigned transitions have been solved and fitted natively.
