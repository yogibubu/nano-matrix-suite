# SOOP runtime integration

The ORACLE chemical contract carries three selective displacement primitives
per three-coordinate center. SMITH combines terminal non-ring motions sharing
the same center and builds ring puckering combinations from endocyclic SOOPs.
The explicit mixed-chart builder replaces both out-of-plane blocks; it does
not retain U primitives in those blocks.

## Entry point

On an enriched file whose current geometry, fragment handoff and ORACLE
contract have already been generated:

```python
from matrix_smith import write_gic_definition_from_oracle_contract

definition = write_gic_definition_from_oracle_contract(
    path, out_of_plane_model="soop",
)
```

The standard GIC section contains the complete definition and frozen SOOP
coefficients. Ordinary value, sparse/dense B and analytic B-prime evaluators
consume it, as does LINK's nonlinear internal-to-Cartesian step service.
Cartesian Hessian transport retains the gradient-dependent curvature of all
unchanged nonlinear coordinates. Only the new affine SOOP rows have zero
second derivatives. SOOP amplitudes have length units (angstrom); their
coefficients and reference offsets survive serialization.

The CSR dispatcher evaluates ordinary primitives with the existing compiled
kernel and SOOP rows analytically, without numerical differentiation.

## Reference frame and lifecycle

Each accepted LINK geometry defines a new **local frozen frame**. ORACLE first
confirms that chemical ownership and topology are unchanged; SMITH then
regenerates the SOOP normals and offsets at that accepted geometry. LINK
reselects the active symmetry block and transports the optimizer Hessian
through the old and new tangent maps before committing the new chart epoch.
There is no continuously moving plane inside an iteration and no finite-
difference derivative hidden in the update.

SOOP is the public SONIC and LINK/Keymaker default. The low-level GICForge
writer retains its legacy default because it also serves Gaussian ReadAllGIC
export, which cannot express a frozen SOOP row; LINK calls that writer with
SOOP explicitly. The legacy U representation is therefore a compatibility
route, not a fallback from a failed SOOP construction. Construction
first combines the two intra-ring SOOPs at each center, then forms ring
puckering combinations across centers. Fused-ring harmonics are reduced
jointly; any missing rank is completed from those same center-ring-local
combinations, never by averaging atoms from different rings. It rejects stale
or singular references and any replacement that does not preserve exact rank.

## Tests

`tests/test_selective_out_of_plane.py` covers primitive support, terminal
selection, ring combinations and analytic derivatives.
`tests/test_soop_definition_runtime.py` covers the standard ORACLE/SMITH file
handoff, full definition round trip, analytic derivatives away from the
reference plane, finite LINK back-transformation, Hessian transport with a
nonzero gradient, and accepted-state reframing for fused-ring naphthalene in
D2h symmetry. These are not an electronic-structure optimization campaign.
