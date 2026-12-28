# Exact density-fitted response contraction: reuse inventory

The tool registry, scientific packages, engines and spectroscopy workflows were
inspected before implementation. matrix-pyscf.tda_operator already owns the
native complete TDA action; matrix-pyscf.damped_response owns the two-branch
GMRES solve and its true-residual acceptance. matrix-numerics.sternheimer owns
spectral preconditioning. None is replaced. matrix-pyscf.resident reuses SCF
scanners, not electron-repulsion response contractions. FAST_TDA and the
matrix-gfn2 imported/two-photon owners use semiempirical kernels; substituting
them would change the physical model and is outside this optimization.

The native molecular PySCF DF.get_jk non-Hermitian branch contracts AO densities
with three-index integrals at every response iteration. Its DF.loop,
DF.range_coulomb and ao2mo._ao2mo.nr_e2 APIs already supply the exact fitted
integrals and their orbital transformation. The missing operation is persistent
occupied-occupied / virtual-virtual tensor reuse for the TDA exchange action.

For X_ia and the same fitted L tensors as the native operator, the exchange
contribution is -c sum(P,j,b) L(P,i,j) X(j,b) L(P,a,b). Native TDA uses a doubled
transition density and -K/2, so c is the unchanged hybrid coefficient. Each
range-separated term retains its native coefficient and fitted operator.
Native PySCF still supplies the orbital diagonal, Coulomb and exchange-
correlation response. No orbital, excitation, grid or pole is removed.

The scientific owner remains matrix-pyscf. A shallow private reference copy
suppresses only native K while preserving native J and exchange-correlation
response. Blocked BLAS contractions add back the same exchange using disk-backed
MO tensors. Cache keys bind the orbitals, molecule, fitting settings, range and
actual three-index data. Native matrix actions, tensors and true residuals must
qualify the new representation before production use.
