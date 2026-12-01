# Oxane CHARM/TEAM+ benchmark

This benchmark is the six-membered saturated-ring validation for the current
ZAFF coordinate contract. ORACLE supplies the ordered ring, SMITH constructs
the three native CHARM height components, and ARCHITECT fits the regular
inverse-radial hyperspherical ring surface and optional TEAM+ valence--ring
couplings. The saved Cartesian MP2/cc-pVTZ energy, gradient and Hessian records
are reprojected onto CHARM.

`mp2_ccpvtz_landmarks` contains the two chair poles and one equatorial
geometry, all evaluated with `MP2/cc-pVTZ Freq=NoRaman`. The two radial
energy--gradient points in `mp2_ccpvtz_radial_chair` constrain radial
confinement without additional Hessians. The lower chair is the reference;
the opposite chair and equatorial landmark lie 1.8280 and 10.1402 kcal/mol
above it.

The complete CHARM contract is rebuilt reproducibly with:

```bash
python tools/zaff/zaff_reproject_ring_scan_contract.py \
  benchmarks/zaff/ring_puckering/oxane/mp2_ccpvtz_landmarks \
  benchmarks/zaff/ring_puckering/oxane/mp2_ccpvtz_radial_chair
python tools/zaff/zaff_team_plus_ring_phase_fit.py \
  benchmarks/zaff/ring_puckering/oxane/mp2_ccpvtz_landmarks \
  benchmarks/zaff/ring_puckering/oxane/mp2_ccpvtz_landmarks/mixed_fit_diagnostic.json
python tools/zaff/zaff_promote_team_plus_ring.py \
  benchmarks/zaff/ring_puckering/oxane/mp2_ccpvtz_landmarks \
  benchmarks/zaff/ring_puckering/oxane/mp2_ccpvtz_radial_chair \
  --fit benchmarks/zaff/ring_puckering/oxane/mp2_ccpvtz_landmarks/mixed_fit_diagnostic.json \
  --field benchmarks/zaff/ring_puckering/oxane/mp2_ccpvtz_landmarks/oxane_mp2_ccpvtz_team_plus.zaff.json \
  --validation benchmarks/zaff/ring_puckering/oxane/mp2_ccpvtz_landmarks/force_field_validation.json
```

The nine-parameter phase design is full rank; the compact seven-parameter
basis has condition number 6.96. Complete-field subset validation promotes
`Stre0015` as the sole source-molecule TEAM+ term: it improves both the mean
nonreference Cartesian-gradient RMS and relative Hessian error. Its parameters
remain oxane-specific until matching ORACLE atom/synthon, bond and ring-role
types pass an intermolecular transfer gate.
