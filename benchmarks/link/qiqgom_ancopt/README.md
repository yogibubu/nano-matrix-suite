# QIQGOM versus ANCopt

Run both optimizers on the identical QIQGOM XYZ input and convergence protocol:

```bash
python benchmark_qiqgom_ancopt.py molecule.xyz \
  --qiqgom-cmd 'qiqgom --fmax 1e-4 --max-steps 500' \
  --ancopt-cmd 'ancopt --fmax 1e-4 --max-steps 500' \
  --output results/molecule.json
```

The JSON records wall time, return status, and iteration count for each method.
The driver appends the geometry path to each command, so method-specific
options remain explicit and the thresholds can be kept identical.
