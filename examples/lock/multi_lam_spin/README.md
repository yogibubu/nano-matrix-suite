# Coupled multi-LAM spin qualification

This example exercises the complete installed LOCK path on two coupled
threefold rotors.  It includes off-diagonal LAM kinetic energy, two
torsion--torsion Fourier terms, coordinate-dependent rotation, product
`C3 x C3` symmetry, an `S=1` electronic state, `I=1` and `I=1/2` nuclei,
quadrupole coupling, anisotropic electron spin--rotation, zero-field
splitting, electron--nuclear dipolar coupling, nuclear spin--spin coupling,
and temperature-dependent hyperfine intensities.

```bash
python examples/lock/multi_lam_spin/run.py \
  --out docs/reports/lock_multi_lam_spin_20261015.json
```

The surface values represent a QM seed.  The same surface arrays are valid
targets for LOCK spectral or global-fit variables; theoretical uncertainties
enter those fits as Gaussian priors.
