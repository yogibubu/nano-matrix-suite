# Resolved OH + methanol capture

Portable input for the general `matrix-vrc-tst` command. Run on Oracle or Mac
Studio, after installing the local nano-MATRIX packages and the kinetics
`vrc-tst` extra:

```sh
cd examples/vrc_tst/oh_methanol
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 matrix-vrc-tst request.json result.json
```

`coordinates.xyzin` retains the ORACLE/SMITH coordinate and attachment-site
information. No manual pivots are supplied. `interaction.json` is the frozen,
charge-free inverse-power representation of the published OH/methanol analytic
surface (Espinosa-Garcia and Rangel, JCP 158, 054302, 2023,
https://doi.org/10.1063/5.0137372). It is not a new ab initio or MC-PDFT surface.
The fit was not made to reaction rates.

The request uses a finite E,J grid, four independent production replicates,
independent surface selection, and the exact separated-reactant limit. It
requests a 2% sampling/domain tolerance; the recorded result meets 0.70% for
twice the thermal standard error at all three temperatures. Grid refinement
and potential-model accuracy are separate checks. The result contains the
complete N(E,J), uncertainties, selected surfaces and energy reference.

Expected rigid-fragment capture rates at 200, 300 and 500 K are respectively
1.9681e-9, 2.0781e-9 and 2.2082e-9 cm^3 molecule^-1 s^-1. Statistical replicate
values and full precision are in the accompanying qualification report under
`docs/reports/vrc_completion_20261106/`.

The two-channel master-equation demonstration additionally reuses the archived
molecular rovibrational and tunnelling data. Its assembly is implemented in
`benchmarks/vrc_tst/couple_methanol_network.py`; those large source archives
are not duplicated in this small example. Neither command launches QM jobs.
