# Dual-level harmonic and anharmonic fields

`matrix_trinity.dual_level.with_cartesian_harmonic_field` combines a high-level
stationary Cartesian Hessian with a native low-level anharmonic field. Atom
order, units and spatial alignment are resolved by acquisition before calling
this general API.

For the common tangent Jacobian J = dx/ds, the quadratic potential is

    F2_composite = J.T H_cartesian_high J.

F3, F4, G0, G1, G2 and the geometric pseudopotential remain the low-level
quantities in their original coordinate chart. Property derivatives likewise
remain in that chart. Native GF modalization then rotates and rescales all
of these tensors consistently. Cubic denominators, deperturbed levels and
resonant mixing are reevaluated using the composite harmonic operator.

This construction identifies the high-level stationary quadratic model with
the common vibrational tangent. It does not translate the entire high-level
PES to the low-level geometry. At a nonstationary point the Hessian chain
rule also includes the high-level gradient contracted with coordinate
curvature, which requires additional acquisition data.

A posteriori addition of harmonic frequency corrections is a separate
approximation. For the sequence spacing E(a+b)-E(a)-E(b)+E(0), every linear
harmonic correction cancels exactly. Rebuilding the operator is needed to
examine the effect of the improved harmonic field on those spacings.

## Acquisition and reproducibility

`benchmarks/gvpt2_rates/build_dual_level_field.py` reads an archived Gaussian
Hessian, validates an explicit element-preserving atom correspondence,
performs mass-weighted rigid alignment, projects the Hessian and records
maximum-overlap mode correspondence. It saves the composite field, remapped
assignments, source hashes and geometry/mode diagnostics. Its tolerances are
input controls. No measured frequency enters field construction.

The resulting F2 is generally nondiagonal in the original field chart.
The field artifact records `coordinate_cartesian_jacobian` for that chart;
`mass_normal_modes` and `displacement_per_q_bohr` describe the new composite
normal coordinates. Reduced quartic coverage continues to describe the
supplied low-level polynomial, rather than newly acquired higher derivatives.

`benchmarks/gvpt2_rates/compare_dual_level_hotbands.py` transports acquired
occupation supports using the mode correspondence and reevaluates them with
the new physical field. The public polyad adapter accepts `seed_components`
for this purpose. A checkpoint from another physical field is not silently
resumed: energies, couplings and convergence history are recomputed. The
native solver and refinement share their contraction workspace within this
new calculation.

## Checks

`tests/test_trinity_dual_level.py` verifies quadratic replacement, identity of
all retained low-level tensors, rigid-rotation and atom-permutation covariance,
and rejection of asymmetric, nonfinite, rank-deficient or nonminimum inputs.

## Symmetry during transport

The automatic builder also records the common ORACLE symmetry actions and
passes them to native modalization. The harmonic eigenvectors and the
transported potential/kinetic tensors preserve group constraints, including
structural zeros. See [TRINITY_FIELD_SYMMETRY.md](TRINITY_FIELD_SYMMETRY.md).

## Replace the in-plane sector only

`build_dual_level_field.py --harmonic-sector in-plane` determines the molecular
plane from the reference geometry. Reflection through that plane defines the
+1 in-plane subspace. `planar_mode_projector` returns its orthogonal projector
P in the metric-whitened native chart. The composite quadratic matrix is

    B_mixed = B_low + P (B_high - B_low) P,
    B = G0^(1/2) F2 G0^(1/2).

Thus the complete out-of-plane harmonic block stays at the low level. The
selection uses geometry and symmetry, not molecular mode numbers or measured
frequencies. The projector must reduce both quadratic fields and commute with
the common group action. In particular, selecting part of a nonabelian
multiplet is rejected. Linear/nonplanar references and inconsistent tangents
are rejected with an explicit diagnostic. The default sector remains `all`.

The projection is exposed directly by the general
`with_cartesian_harmonic_field(..., harmonic_projector=P)` API. Potential,
kinetic and electrical higher derivatives retain their low-level source;
modalization and virtual denominators are then recomputed. Source frequencies
for out-of-plane modes are preserved, while their final anharmonic levels can
still change through coupling to the updated in-plane sector.
