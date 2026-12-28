# Four independent S1 torsion controls

All 44 budgeted electronic calculations completed normally on oracle.sns.it.
The final four controls were acquired after the parameters and forecasts in
`frozen-models.json` were archived and committed (b5677abd). They were not
included in any parameter objective. The exact approved route, 32 threads,
128 GB and maximum two simultaneous jobs were preserved.

## Outcome of the frozen family

None of the 84 frozen candidates passes both fixed independent gates:
50 cm^-1 in energy and 250 cm^-1/radian in each torque. The best normalized
maximum gate violation is candidate 48, a periodic Hermite residual with a
local two-root prior (diagonal centroid, length 0.7, regularization 1e-8).
Its training maxima are 0.9302 cm^-1 and 4.6580 cm^-1/radian.

| Independent angles (degrees) | Absolute energy error (cm^-1) | Maximum absolute torque error (cm^-1/radian) |
| --- | ---: | ---: |
| 15, 15 | 8.8067 | 76.0429 |
| 45, 30 | 3.0022 | 1124.0270 |
| 30, 105 | 142.2617 | 1234.5891 |
| 89.9375, 90.0625 | 0.0381 | 0.8321 |

The local near-degenerate check is reproduced, but the mixed-angle
interpolation fails. A small training residual does not qualify this model.
The full-period grid screening is retained separately; it does not substitute
for independent energy/gradient validation or a stationary-minimum audit.
No S1 nuclear spectrum is authorized by a failed fit qualification.
The earlier qualified S0 Fourier model is unaffected.

`independent-results.json` retains every control observation, execution
record and unchanged forecast comparison for all candidates.

## Preserved records

The six preceding mixed/near-gap points and four new controls are backed up
as `torsion-final10-completed-records.tar.gz` on Oracle and in
`VIBRONIC/numerical_evidence/pterphenyl_torsion_20261101/` on the laptop.
The archive contains inputs, logs, formatted checkpoints and execution/
authorization records. Binary checkpoints remain on Oracle.

- Size: 117972343 bytes.
- SHA-256: 02887e636b736190ee03f9bc0328f2dfda5d967f16a1da388f0f9fc691498c50.
- The large archive is kept outside Git; its manifest and numerical results
  are versioned.

## Additional diagnostic

A separate reuse of the existing global two-root Fourier family is a
post-validation development diagnostic. It uses the same 23 training
geometries and the already available two excitation energies; the four new
control values remain outside its objective. It is not part of the frozen
pre-acquisition qualification and must not be described as a new blind test.
No additional electronic acquisition is part of this diagnostic.

The additional diagnostic is complete: none of its 24 candidates passes the fixed training and control gates. The complete report is `global-pair-diagnostic.json`.
