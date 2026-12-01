# General covariant-momentum rotation terms: DMTP qualification

The three terms fitted here are the anticommutators of
`sum_mu (p_mu-rho_mu.J)^2` with `J^2`, `Ja^2`, and `Jb^2-Jc^2`.
Their implementation is in `matrix_rovib.pi2_rotation` and is connected to
the public `LAMRotationSurface.pi2_rotation_MHz`, `solve_lam_rotation`, and
`fit-lam` paths. The module accepts one to four LAM coordinates and contains
no molecular symmetry labels or assignment rules.

`comparison.json` compares the final 157-line RMS with the published rounded
XIAM residuals and records a separate 130/27 split. The all-line result is
numerically lower by 0.017 kHz. This difference is smaller than the rounding
of the published residuals; the 27 held-out lines remain worse than XIAM.
The saved optimizer reached its evaluation limit, so this result is a
qualification of the operator and implementation, not a converged claim of
superiority. `evaluation.json` independently reevaluates the saved parameters
with the current general operator and checks the Jacobian by finite difference.

Run the producer from the repository root, with the compiled LOCK extension
available, using the six positional inputs listed in the parent `README.txt`
and the additional `--pi2-rotation` option. The saved `model.json` records
the input hashes, basis choices, coefficient scale, and 157-line fit scope.

## Frozen 130/27 diagnosis

`split_converged_fit.json` records a numerically converged 130-line fit using
SVD-whitened parameters and predicate widths selected by five-fold internal
cross-validation on those 130 lines. An independent call to the current
`producer.py` reproduced its frequencies and checked its analytic Jacobian.
Its RMS is 1.808861 kHz on the 130 fit lines and 1.352994 kHz on the 27
excluded lines. The rounded published XIAM residuals have RMS 1.298004 kHz
on the latter lines, but XIAM was fitted to all 157 lines.

Run `python diagnose_split.py` to rebuild `split_diagnosis.json` from the
saved frequencies, Table S5, and the frozen split. The 27 excluded components
form only eight rotational transitions. A descriptive bootstrap resampling
whole transitions gives a 95% interval that includes zero for the LOCK minus
XIAM RMS difference. The published study also reports unresolved splittings
near 10 kHz in some (00) and (01) lines. Its XIAM Fit II contains the three
`Dpi2` operator families that LOCK now supports, although the numerical
coefficient conventions have not been proven identical. Neither the residual
pattern nor the source model identifies a further general operator to add.

The 27 lines have been inspected during model development and must not be
treated as a pristine validation set for subsequent operator selection. No
additional operator or fit was introduced on the basis of this diagnosis.
