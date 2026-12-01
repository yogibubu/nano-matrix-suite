# Non-collinear Stark and Zeeman fields

This example uses the HO2 constants of the LOCK literature fixture and mixes
all field-free `M_F` components with non-parallel laboratory electric and
magnetic fields. It also evaluates line strengths for an arbitrary laboratory
polarization.

```bash
matrix lock fields \
  examples/lock/noncollinear_fields/rotor.xyzin \
  examples/lock/noncollinear_fields/spin.json \
  --n-max 2 --dipole-debye 1.41 0.0 0.0 \
  --electric-field-vector-v-cm 120.0 35.0 80.0 \
  --magnetic-field-vector-t 0.0002 -0.0001 0.0007 \
  --polarization 0.70710678 0.0 0.70710678 \
  --temperature-k 10 \
  --out noncollinear-levels.json --lines noncollinear-lines.csv
```

The result schema records both vectors, the full mixed basis, eigenvectors,
Hermiticity, and residual diagnostics. Rotating both vectors onto the same
axis recovers the block-diagonal collinear limit.

