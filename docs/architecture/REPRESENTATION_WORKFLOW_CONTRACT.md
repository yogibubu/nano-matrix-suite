# Representation workflow contract

SMITH owns the representation contracts. LINK owns the canonical internal-to-
Cartesian realization, MIFUNE owns propagation, and surface providers own only
their energy/gradient evaluators. A consumer may validate or adapt a request,
but it must not reimplement another package's geometry algorithm.

The scalar SONIC chart remains the compatibility path for local optimization.
Global PES exploration and basin interpolation use the explicit periodic
embedding; rigid exploration uses the quaternion pose contract; QM backends
receive Cartesian coordinates. Unsupported modes fail closed unless a scalar
fallback is explicitly requested and recorded.

EVB and DeltaML require a `BasinTransitionContract`. The contract specifies
basin identifiers, switching coordinate, coupling-model ownership and switching
width; it does not prescribe a scientific coupling formula. That formula stays
with the provider and can therefore be validated independently.

The canonical ownership and supported consumer matrix is recorded in
`config/representation_contract_manifest.json`.

The optimizer accepts a periodic representation request and routes coordinate
realization through the shared LINK adapter. Derivative conversion is analytic
and is checked against finite differences. EVB requires a basin transition
contract, while DeltaML records are serialized as
`matrix.smith.delta_ml.record.v1` with explicit QM and dataset provenance.

The GUI job status displays the active representation, basin identifier and an
explicit fallback marker when those fields are supplied by the runner.
