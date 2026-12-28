# Complete-field validation before capture

The active KeyMaker entry is `bane-qualified-capture.v2`. The historical v1
description is preserved in `matrix_core/data/keymaker_protocol_archive`.

## Frozen electronic set

Define retained and validation configurations before fitting. Preserve every
validation identity across refinements, together with its complete energy and
gradient block. Acquire no new electronic points in a saved-data refit.
Hyperparameter selection, normalization and regularization use retained rows
only. Electronic state continuity and converged energy/gradient responses are
part of reference qualification.

## Scalar field

Fit a single scalar energy with its differentiated forces. Retain the physical
long-range reference and a positive short-range repulsion. Fit modifications
must preserve fragment symmetries and the coordinate chain rule. Numerical
shape checks concern the complete potential, including every fitted term.

## Mandatory complete-set gate

Electronic coverage uses `matrix.architect.capture_electronic_coverage.v2` and
contains a `matrix.architect.capture_validation_set.v1` record:

- `model_sha256`: the exact model bytes authorized for use;
- `retained_ids`, `fit_configuration_ids`: identical unique sets;
- `validation_ids`, `control_catalog_ids`: identical unique sets, disjoint from
  retained configurations;
- `observations`, `predictions`: complete energy/projected-gradient arrays in
  retained-then-validation order;
- `excluded_targets_used_for_fit: false`,
  `electronic_references_qualified: true`;
- `energy_unit: hartree`, `gradient_unit: hartree/bohr`.

`matrix_architect.capture_generation.verify_capture_validation_set` recomputes
both maximum errors over every retained and validation configuration. Each
must be at most 1e-4 atomic units. Regional coverage controls must belong to
this complete validation set. Missing, changed, nonfinite or failing evidence
blocks both capture integration and field-guided acquisition. A passing radial
subset cannot authorize another angular region with a known failed control.
Requests without an explicit reaction-contact specification must supply the
same record as `complete_field_validation`, with its digest in `input_sha256`.
Omitting reaction intent cannot bypass complete-field validation.

## Capture convergence

Electronic qualification, integration uncertainty, surface-grid refinement and
surface-domain convergence are separate requirements. Optimize complete
disjoint surfaces at fixed energy and angular momentum, allowing independently
varied symmetry-inequivalent contact radii. Preserve the physical energy zero,
statistical normalization and incident-state definition across comparisons.

Report selection of inner/outer boundary surfaces and compare nested,
physically admissible families with matched random samples. Refining a grid at
fixed bounds tests the grid only. Neither stable product rates nor enclosure
of a single stationary geometry establishes a converged capture bottleneck.
A boundary-active result remains a finite-family result until domain
convergence is established with a qualified field.
