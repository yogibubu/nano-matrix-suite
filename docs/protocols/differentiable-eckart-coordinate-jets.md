# Differentiable Eckart coordinate jets

KEYMAKER protocol: `dvr-eckart-coordinate-jet.v1`.
Scientific owner: `matrix_dvr.eckart_jet`.

The local rotation is computed from the isolated maximal quaternion root. For
the centered covariance S, let b be its axial antisymmetric part and
A = S + S transpose - trace(S) I. In the scalar-positive quaternion patch the
three-vector v solves

    b + A v - (trace(S) + b.v) v = 0.

Four Newton steps starting at v = 0 give the local implicit rotation jet
through the required fourth order. The row rotation is

    R = I + 2 ([v]cross + [v]cross squared) / (1 + v.v).

This construction remains regular for a nonlinear planar molecule. Its local
response contains the nonzero principal inertia sums; it does not differentiate
the singular vectors of a rank-deficient Cartesian covariance.

## Qualification

1. Freeze the masses, reference, normal-vector gauge and normalization.
2. Differentiate the common coordinate map used for potential and properties.
3. Use an independent value-only proper alignment to check its complete first
   and second coordinate derivatives. `audit_coordinate_jet` provides this gate.
4. Check kinetic-metric covariance through its second derivative, which also
   checks the cubic geometry transport.
5. Include the source force contracted with the fourth coordinate derivative
   at a nonstationary reference. Check directional higher derivatives when a
   new geometry-map implementation is introduced.
6. Save the protocol/owner fingerprints and the independent audit alongside
   the field. A first-derivative, frequency or tensor round-trip check alone is
   insufficient to qualify the nonlinear coordinate map.

SVD remains suitable for independent finite-geometry value alignment. A local
Newton rotation is a derivative owner, not an unrestricted global alignment.
This protocol does not alter the electronic calculation level, acquire new QM
points, qualify a stationary approximation, or qualify a global DVR potential.
