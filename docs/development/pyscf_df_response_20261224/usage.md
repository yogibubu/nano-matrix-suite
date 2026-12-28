# Exact DF exchange reuse for damped response

This opt-in path retains the complete native PySCF TDA operator and both
frequency branches. It changes the exchange contraction, not the physical
Hamiltonian, poles, dipoles, orbital space or acceptance tolerance.

```python
from matrix_pyscf.tda_operator import prepare_tda_operator
from matrix_pyscf.damped_response import PySCFIterativePolarizability

# mf is an already converged real closed-shell native molecular DF reference.
prepared = prepare_tda_operator(mf, df_exchange_cache=cache_directory)
response = PySCFIterativePolarizability(
    mf, prepared_operator=prepared, tolerance=1e-9)
alpha = response.tensor(laser_nm=514.5, damping_hartree=0.0037)
```

The operator can also be supplied to the existing native root check through
its batched action. Reusing the prepared object avoids rebuilding the exchange
tensors and exchange-correlation response for the subsequent damped solve.
Every accepted response is checked against the unmodified native PySCF action,
in addition to the cached action.

The cache binds molecule, orbitals, actual fitted integrals, auxiliary basis,
range separation and PySCF version. Completed and partial files are checksummed.
An interrupted transformation resumes from its last complete auxiliary block.
Disk storage is proportional to the auxiliary dimension times the sum of the
squared occupied and virtual dimensions; available space is checked first.
The contraction uses bounded auxiliary and right-hand-side blocks. Temporary
BLAS thread limits are confined to scopes without nested native OpenMP work.

The contact benchmark enables this path with
`MATRIX_PYSCF_DF_RESPONSE_CACHE=1`. Its frozen SCF and root checkpoints remain
authoritative. Optional unfinished GMRES vectors are initial guesses only;
their geometry, SCF, wavelength, damping and bytes are validated before reuse.
No incomplete response is exported as a tensor.

## Qualified molecular control

`molecular-results.json` records the fixed-field CAM-B3LYP control, using saved
SCF orbitals and zero new SCF cycles. The relative complex-action error is
4.43e-14 and the complete tensor error is 1.30e-15. The maximum independent
native residual is 1.84e-10 at an acceptance threshold of 1e-9.

For the same complex vector, the original action took 6.06 seconds and the
first cached implementation 3.63 seconds (1.67 times faster). These timings
describe that molecular control, not the metal-containing systems or an
end-to-end production speedup. Later batching and preparation-thread controls
are checked separately on the metal-containing frozen reference.

## Qualified metal-containing control

`Ag-results.json` records the same CAM-B3LYP density-fitted operator on the
saved Ag contact SCF reference. All 150443 occupied/virtual excitations remain
present. Three preserved original-native products agree with the cached action
to a combined relative error of 1.68e-12. Preparation took 454.96 seconds and
the batch of three actions 133.36 seconds. This comparison checks the operator;
it is not a completed molecular Raman response or a matched native timing.
