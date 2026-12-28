# Gaussian corrections and external H2CO observations

`DPCS3.xyz` is the archived double-hybrid reference geometry (atom order C O H H).
`observations.csv` keeps published ground-state rotational constants separate
from resonance-free isotope-specific vibrational corrections and electronic
rotational corrections. Sources and precision are recorded in `provenance.json`.
The electronic contribution is `-(me/mp) g_rot,aa Be`; it is subtracted, along
with DeltaVib, when constructing semiexperimental equilibrium constants.
The rotational g tensor is not the electron-spin g tensor.

The vibrational field is the archived revDSD cubic field. The electronic
responses are isotope-specific B3LYP/aug-cc-pVTZ calculations at that geometry.
This example is not a new complete high-level structure determination.
Some experimental constants are rounded catalog summaries. Empty sigma columns
retain computational unit weights in rotational constants, propagated to the
chosen moments; they do not represent measured uncertainties.

Use the existing MORPHEUS fit interface with `coordinate_model="gic"`,
`observable="moments"`, and `rotational_components="AC"`. SMITH constructs
Effective Symmetry-Adapted Local Coordinates (ESALCs). Three totally symmetric
coordinates are active; the planar identity makes all three moments dependent.
`tests/test_morpheus_esalc_rotational_frame.py` also checks an independent
symmetry-Cartesian fit, a rotated/translated input, and checkpoint restart.

For a native L9999 export, first attach the calculated isotope corrections to
separate observations using:

```
morpheus import-gaussian --geometry DPCS3.xyz --observations measured.csv \
  --corrections gaussian.out --output observations.csv
```

The labels and atom-ordered isotope masses must match exactly. This import
preserves measured constants, weights and any independently supplied electronic
correction. It rejects ambiguous multiple export blocks and incompatible units.
