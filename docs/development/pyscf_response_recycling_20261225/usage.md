# Complete-space electronic response

The optimized path keeps the native PySCF Tamm–Dancoff operator, all occupied
and virtual orbitals, the native quadrature and the requested response tolerance.
Exact fitted exchange is shared with native Coulomb and exchange–correlation
contractions or equivalent molecular-orbital contractions. Generalized gradient
approximation (GGA) kernels include density and all three density derivatives.

For the qualified driver, use a persistent cache directory and:

```sh
export MATRIX_PYSCF_DF_RESPONSE_CACHE=1
export MATRIX_PYSCF_DF_CONTRACTION=compiled
export MATRIX_PYSCF_RECYCLE_SPACE=20
export MATRIX_PYSCF_RECYCLE_PRECONDITIONER=bfgs
export MATRIX_PYSCF_AO_DF_CHECKPOINT=1
export MATRIX_PYSCF_GRID_BACKEND=auto
```

`prepare_tda_operator(mf, df_exchange_cache=directory)` supplies the same frozen
operator to root qualification and complex response. The response retains both
frequency signs and all three Cartesian dipoles. Every newly accepted component
passes a fresh native PySCF residual test.

## Reused work

Native auxiliary integrals are saved in their completed PySCF representation,
without changing the original factorization. Atomic records bind the molecular,
auxiliary, range-separation and software identities to a file checksum. A restart
restores in-core arrays when the memory budget permits; otherwise native HDF5
reading is retained. Explicitly supplied fitting data remain under user control.

Molecular-orbital GGA values and Cartesian derivatives are saved in bounded grid
blocks. The direct contraction uses two forward and two reverse large matrix
products. Packed response vectors and work arrays are reused between blocks;
packing storage is bounded and right-hand sides are grouped in fours.

Original Krylov vector/action pairs are shared between the six equations. A
small block-BFGS inverse preconditions the complete operator. Original residual
updates and final full-space GMRES polishing prevent finite-precision recycled
images from setting the stopping criterion. Native acceptance remains unchanged.

## Representation choice

`MATRIX_PYSCF_GRID_BACKEND` accepts:

- `native`: native AO Coulomb and GGA contractions with cached exact exchange.
- `mo`: complete cached MO Coulomb and GGA contractions.
- `auto`: compare the differing contractions on the first nonzero batch, using
  reference/candidate/reference timings. MO is selected only when agreement is
  within 1e-10 and measured speedup is at least 1.05. The shared exchange is
  evaluated once after this comparison. The choice remains fixed for the run.
- `manual` (default): retain the existing optional individual switches
  `MATRIX_PYSCF_DF_COULOMB_CACHE` and `MATRIX_PYSCF_MO_XC_CACHE`.

Automatic timing records bind the frozen electronic reference, code, software,
hardware and thread budget. A compatible restart reuses the choice. A stored
native choice skips loading rejected MO grid data. Unsupported functionals keep
the native route in automatic mode; explicit MO mode requires supported GGA.

The calibration compares steady-state contractions after cache preparation.
Preparation and calibration costs must be reported separately from uninterrupted
six-response timings. A kernel speedup is insufficient evidence of total speedup.
