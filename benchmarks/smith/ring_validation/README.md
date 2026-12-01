# Reproducible ring-coordinate validation

`protocol.json` freezes systems, coordinate families, deterministic geometry
generation, numerical steps, tolerances and reporting metrics before the
validation is run.  A failed threshold remains visible in the report; the
runner must not silently discard geometries or retune a family-specific
displacement.

The five gates are analytic derivatives and rigid-motion covariance,
topological generality, conditioning on 96 geometries, matched Cartesian
back-transformations, and a compact GFN2-xTB Hessian-locality screen.  Final
ab initio Hessians are deliberately outside the automatic screen and become
mandatory only if the manuscript makes an explicit force-field-transfer
claim.

Cremer--Pople coordinates are treated as the canonical rectilinear control,
balanced flaps as the default sparse working chart, CHARM
as a global verification chart, local-U as compatibility mode and endocyclic
dihedrals as a deprecated legacy control.

The completed outcome and exact reproduction commands are collected in
`VALIDATION_REPORT.md`; machine-readable case data are under `results/`.
