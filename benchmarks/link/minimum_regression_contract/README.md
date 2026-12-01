# LINK minimum regression contract

This corpus keeps minimum optimization independent from transition-state
protocol development. It freezes six covalent and twelve noncovalent
GFN2-xTB 6.7.1 results from the accepted LINK/SONIC publication campaigns.

The covalent set covers cubane, three flexible carbohydrates, saccharin and
ferrocene. The noncovalent set covers six complexes in both pseudobond and
rigid-fragment exponential-map representations. Every record contains native,
analytic-LINK and energy-only-LINK iteration counts; LINK energies and backend
evaluation counts are retained as additional regression observables.

`load_minimum_regression_contract()` verifies both source manifests and both
CSV files by SHA-256 before exposing any case. The acceptance policy is
explicitly `MINIMUM` and forbids transition-state fallbacks. A fresh scientific
qualification may use tolerances from `manifest.json`, but changing the frozen
records requires replacing the corpus and its provenance rather than editing a
test expectation.
