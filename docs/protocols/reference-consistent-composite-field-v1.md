# Composite fields at a shared electronic reference

Mandatory KeyMaker protocol: `trinity-reference-consistent-composite-field.v1`.
Executable owner: `matrix_trinity.reference_consistent_composite`.

## Frozen contract

The electronic reference need not be a high-level stationary point. Its
geometry, atomic order, isotope masses, coordinate definitions, full normal
vectors, normalization, source tensors and electronic method are frozen before
assembly. An acquired direction moves every primitive according to its normal
vector. A primitive bond curvature is not a normal-mode curvature.

In dimensionless coordinates with reference metric G0 = diag(omega_ref), the
potential curvature K and harmonic frequency are different quantities. For a
diagonal stationary model, omega_new = sqrt(omega_ref * K_new).

For each acquired direction replace the current first derivative and diagonal
second derivative by the high-level values, exactly once. Preserve unacquired
mixed terms and lower-level electronic higher derivatives. With one symmetric
energy pair the slope and curvature are finite-step estimates; retaining them
does not establish their numerical accuracy. No further electronic acquisition
is authorized by this protocol.

The resulting potential contains its linear term. It must not be passed as a
stationary reference to VPT2. A stationary perturbative calculation requires a
qualified recentering of the complete Hamiltonian, or a separately established
stationary reference. A variational calculation can retain the linear term,
provided the complete potential and operators are qualified on its domain.

## Coordinate and reference changes

For a same-origin map q = q(x),

    dV/dx_i = V_a q_a,i
    d2V/dx_i dx_j = V_ab q_a,i q_b,j + V_a q_a,ij.

The fourth derivative contains all set-partition chain terms, including
V_a q_a,ijkl. A stationary-only transformation drops this term and is forbidden
when the force is nonzero. The executable pullback requires map derivatives
one through four, even if some happen to vanish.

Changing only the expansion point of a quartic polynomial preserves that
polynomial; it does not recover missing physical fifth and higher derivatives.
Electronic reference sensitivity must therefore be distinguished from exact
polynomial transport. Recentring or changing Hamiltonian coordinates transports
the potential, full metric, kinetic scalar, dipole and rotational operators
together, using the complete coordinate-field owner. Replaced variational and
perturbative contributions use matched counterterms once.

## Acceptance and provenance

Assembly produces a new artifact and a receipt bound to the input tensor
content and immutable protocol SHA256. Duplicate update identities, changed
references, absent slopes and missing transformation orders are fatal.
Assembly is explicitly separate from spectral qualification. In particular it
does not qualify a global XH potential, a multidimensional LAM surface or a
mixed resonance. Dense DVR nodes still come exclusively from a qualified
analytic fit under `dvr-sparse-analytic-fit.v1`.

Small CC/lower-level curvature differences are useful diagnostics, not proof
of a correct spectrum. Compare matching directions, operators and references;
never tune acceptance thresholds or force constants against experimental bands.

Changes to these scientific rules require a new version and explicit user
approval. Historical protocol resources and results remain unchanged.
