# Adaptive validation of contact fields

This revision permits the observation-role changes requested by the user on
20 November 2026. It does not change the electronic method, the energy or force
tolerances, or the qualification required before capture. Version 1 remains
the frozen-role protocol; its records must not be overwritten.

KEYMAKER resolves `zaff-contact-field.v2` (alias
`zaff_contact_field_adaptive`) to
`matrix_architect.adaptive_validation.run_validation_transfer`. The installed
catalogue is version 29. Its finite request binds the model and saved complete
observation/prediction blocks by SHA256, supplies the coverage minima and the
transfer budget, and records the explicit authorization. The output is a new
role-transfer receipt. This entry point plans a revision; refitting and complete
field qualification remain required before capture.

## Finite initial design

Choose an initial training set and a larger validation pool from independent
reference data or a geometric design. Record the channels, radial strata and
orientation descriptors before fitting. Set minimum remaining validation
counts and coverage requirements for the intended capture domain. A sufficient
total count alone is not a stopping criterion. Any new electronic acquisition
requires its own authorized finite budget.

## Iterative refinement

Fit one scalar energy function to the complete energy/gradient blocks of the
training geometries. Select its coefficients and numerical regularization from
training data. Evaluate every remaining validation geometry with the same
scalar function and its derivatives. For each geometry define

    score = max(abs(energy error)/energy tolerance,
                max(abs(projected-gradient error))/gradient tolerance).

If all scores are at most one and the validation coverage is sufficient, stop.
Otherwise transfer a finite batch of the largest failing scores to training,
including the entire energy/gradient block. Preserve a versioned receipt of
the identities, previous roles, scores, model identity and authorization.
Refit and repeat; never remove a failing geometry from the acquired data.

Before each transfer verify that the remaining pool still meets the declared
minimum counts, channels, radial coverage and orientation coverage. If a
transfer would exhaust coverage, it cannot qualify the field. Retaining only
easy points is not permitted. A failed training block also requires correction;
it cannot be hidden by a successful validation pool.

## Stopping and reporting

Both retained and remaining validation blocks must satisfy absolute errors
of at most 1e-4 hartree and 1e-4 hartree/bohr. Report the initial, transferred
and remaining counts, their identities, channel/radial distributions, and
maximum energy and gradient errors separately. This is adaptive validation,
not a blind external test or an uncertainty interval. A separate untouched
test, when present, must be identified as such.

The fit threshold and coverage checks authorize only the numerical fit stage.
The complete scalar evaluator must also pass derivative consistency, rigid
covariance, asymptotic/shape, electronic-domain and implementation-identity
checks before the qualified BANE entry point accepts it. Capture convergence
is then checked separately, including independent contact radii and the flux
weight at each boundary.

## OH + methanol observation-role revision

The authorized revision uses the same 316 acquired geometries and targets:
266 initial training geometries and 50 initial validation geometries. Eight
failing validation geometries were explicitly transferred to training, giving
274 training and 42 remaining validation geometries. No electronic calculation
was added for this transfer.

The remaining pool contains 17 C–H and 25 O–H geometries. Its radial ranges are
2.1199–6.0000 and 2.5000–8.0000 angstrom, respectively. In three radial strata
bounded at 11/3 and 29/6 angstrom, the counts are (5, 2, 10) and (10, 4, 11).
These are recorded coverage observations for this authorized revision, not
retroactively declared prospective selection criteria.

Maximum errors on the remaining validation pool are 5.7198356e-5 hartree
(12.55 cm^-1) and 9.9172387e-5 hartree/bohr. Training maxima are 3.5377794e-6
hartree and 6.1534474e-7 hartree/bohr. The role receipt and scalar-residual
verification are archived in
`docs/reports/vrc_authorized_eight_promotion_20261120/`.
These observation checks alone do not certify the complete field or capture.
