# Public CH3O assigned-spectrum qualification

This example uses the assigned lines and SPFIT parameter file distributed with
the Supporting Information of Martin-Drumel *et al.*, J. Phys. Chem. A 129,
754 (2025), DOI `10.1021/acs.jpca.4c07638`. The source files and their identity
records are frozen under `tests/fixtures/lock`.

Run the public LOCK adapter with an official CALPGM `spfit` executable:

```bash
python examples/lock/ch3o_calpgm/run_fit.py \
  --spfit /path/to/spfit \
  --out ch3o-lock-calpgm.json
```

The split is based on measured frequency: records at or below 371 GHz form the
fit set; higher-frequency records are predicted with zero SPFIT iterations.
The current fixture contains 559 nonzero training records, 411 validation
records, and one zero-frequency definition record. The frozen result gives
training and validation RMS residuals of 0.047703 and 2.385872 MHz.

The JSON field `native_lock_hamiltonian` is deliberately `false`. This example
qualifies LOCK's CALPGM parser, aggregate `N,K,v,nn,F` quantum-number handling,
data split, process orchestration, and report contract. It does not claim that
LOCK natively implements all 38 CH3O SPFIT operators.

