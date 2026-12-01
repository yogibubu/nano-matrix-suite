# Variational rovibronic handoff

This example exercises the complete public path. The script treats its grid as
the ESALC sampling result, TRINITY contracts the two-state diabatic field, and
LOCK diagonalizes LAM, electronic, spin and rotation angular momenta together.

```bash
python examples/lock/variational_rovibronic/build_model.py
matrix lock variational-rovibronic \
  examples/lock/variational_rovibronic/lock-variational-rovibronic.npz \
  --j-min 0.5 --j-max 3.5 --levels-per-block 8 \
  --assembly-backend matrix-free \
  --out examples/lock/variational_rovibronic/lock-variational-levels.json \
  --lines examples/lock/variational_rovibronic/lock-variational-lines.csv \
  --temperature-k 20
```

The model includes a contracted internal hyperfine matrix and a coordinate
dependent body-fixed dipole. The generated NPZ, JSON, and CSV files are runtime
artifacts and are not tracked.
