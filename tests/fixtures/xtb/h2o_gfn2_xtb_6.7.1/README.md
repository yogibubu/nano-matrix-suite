# Real xTB 6.7.1 / GFN2-xTB water Hessian

These native files were produced by an actual xTB 6.7.1 Hessian calculation
on optimized H2O coordinates. The fixture is immutable input for adapter and
provenance regression tests; it is not synthetic data.

The three checksummed scientific artifacts are `hessian`, `xtbopt.xyz`,
and `vibspectrum`. `xtb_provenance.txt` retains the version and Hamiltonian
lines needed to reconstruct complete provenance without relying on an ignored
generic `.out` filename.
