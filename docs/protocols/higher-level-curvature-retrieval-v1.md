# Immutable higher-level curvature protocol

Protocol: `trinity-higher-level-curvatures.v1`.
Owner: TRINITY; entry point: KEYMAKER, by protocol identifier.
Manifest SHA256: `dbcf4978114183b851378c83075f0966cf9fefcaf1a93d90623d6acf5a1d8501`.
Catalog: `nano-matrix-keymaker-protocols-v15`.

The v1 manifest, its scientific gates and past requests/results are immutable.
An alteration requires a new version and explicit user authorization. A new
molecule uses a new request, not a modified protocol. Existing electronic
samples and checkpoints must be reused when their identities match.

## Frozen request

Record and hash the parent force field, Cartesian reference, atom order,
isotopologue/masses, conformer, internal-coordinate definition, Cartesian
back-transformation and normal-mode scaling. Record electronic state, exact
method/basis, frozen-core scope, triples scaling and relativistic treatment.
CCSD(T*)-F12c and CCSD(T)-F12c are distinct sources. Archive original output or
primary literature table and its extracted rows. Define uncertainty limits,
sampling steps, displacement units and assignment evidence before application.
Do not infer a correspondence solely from sorted frequencies.

## Two allowed retrieval routes

1. **Directional electronic derivatives.** Evaluate existing energy or Hessian
   artifacts in the frozen reference chart. For finite differences retain
   reference and both signs at two or more declared steps, energy/state
   consistency and step-contamination diagnostics. Curvilinear Hessians away
   from a stationary point include the gradient-dependent transformation term.
   Retain the high-level gradient. If the mixed minimum changes, recenter on
   that potential and transport potential, full metric/scalar and properties
   jointly. A neglected residual gradient needs an explicit bounded energy
   effect over a stated domain. No acquisition is launched by the retrieval
   API; a deficient data set produces a pending requirement, not automatic jobs.
2. **Literature harmonics.** Require a primary citation and table/row,
   conformer/isotopologue identity, unscaled harmonic frequencies and a unique
   symmetry-constrained assignment. Report whether common mode shapes are an
   assumption or established with eigenvectors. Near-degenerate modes require
   subspace information; scalar rank matching is rejected. Literature supplies
   no high-level gradient: retain the source gradient and document this limit.
   Missing uncertainty evidence cannot be replaced by an invented reported
   error bar. A declared method-transfer tolerance is different from a published
   uncertainty and must be identified as such in the source extraction.

For dimensionless source normal coordinates with `G0_ii = omega_ref_i`, the
literature conversion is `K_high_i = omega_high_i**2 / omega_ref_i` in cm^-1.
A directional energy curvature is already K and must not be squared again.
Dimensional or physical bond curvatures require their own certified coordinate
transformation before this API. Never add a frequency difference directly to a
fundamental and call that a hybrid force field.

## Replacement and provenance

`prepare_higher_level_curvature_update(request, artifact_root=...)` validates
source hashes and produces a ledger. Required request schema is
`matrix.trinity.higher_level_curvature_request.v1`; the module documents the
fields. The ledger contains `target-current`, gradient policy, source hashes,
protocol fingerprint and request fingerprint. It does not mutate the field or
certify assignment evidence independently of the submitted source records.

The field consumer verifies the parent hash and that `update_id` has not already
been applied, replaces only acquired entries once and writes a new field with
the updated ledger. It must not overwrite sources/checkpoints. Unacquired mixed
terms remain from the source. If a diagonal potential is subsequently refined,
subtract the CURRENT cut before inserting its replacement: do not add the same
curvature again. After coordinate changes, transform complete tensors, not an
incomplete semidiagonal slice pretending it is complete.

## Distinct acceptance gates

A qualified curvature ledger is not a stationary-field certificate, global
profile certificate, variational eigenstate certificate or experimental
accuracy claim. For variational XH coordinates require physical-bond f2/f3/f4,
step stability, inverse-distance/Morse-matched construction, independent
in-budget electronic validation, global shape and modal/domain controls.
Follow `dvr-sparse-analytic-fit.v1`: dense DVR nodes are evaluations of the
analytic fit, never new electronic midpoint calculations. Insufficient f3/f4
or failed interpolation is not repaired by tighter CI convergence.

Archive failed fits. Experimental fundamentals are used only for subsequent
comparison, never assignment of high-level curvature sources, fit selection or
threshold tuning. State electronic-field, assignment, numerical and spectral
uncertainties separately. Operator and property accuracy have independent
provenance; a high-level potential does not upgrade a lower-level dipole field.

No test or molecular acquisition is launched by installing this protocol.
