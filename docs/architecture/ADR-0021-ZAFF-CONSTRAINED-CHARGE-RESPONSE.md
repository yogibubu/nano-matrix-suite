# ADR-0021: ZAFF constrained charge response on general sites

- Status: accepted
- Date: 2026-07-24

## Context

ZAFF requires efficient polarization without abandoning its continuous,
topology-independent collective field. The reference electronic level is
already defined: complete CM5 charges with matching Mayer bond orders when
available, otherwise the complete ORACLE electronegativity/Pauling level.
ORACLE also supplies continuous atomic polarizabilities.

Two response models were considered. Atom-centered induced dipoles conserve
charge and are naturally size consistent, but lone-pair anisotropy and
charge-transfer response require additional site machinery. Conventional
global QEq supports charge flow but produces unphysical long-range
electronegativity equalization and a dissociation catastrophe.

## Decision

The primary ZAFF polarization model is a local split-charge QEq/SQE response on
general Gaussian sites:

```text
q(R) = q_reference + C(R) p
```

Each column of `C(R)` adds and removes the same charge, so total charge is
conserved identically. Channel memberships are smooth distance functions that
vanish asymptotically. This prevents charge transfer between separated
fragments without introducing hard topology, intra/intermolecular labels or
1-2/1-3/1-4 classes.

Sites are affine functions of atomic positions. They may be atom centered,
off-atom lone pairs, ring/interaction centers or united atoms. Negative affine
weights are allowed for extrapolated lone-pair positions and give an exact
site-to-atom force chain rule. An optional methyl united-atom level condenses
`(C,H,H,H)` while conserving charge and summed polarizability.

The response is variational. Reference channel biases make the supplied
CM5/ORACLE distribution stationary at its reference geometry. Hardnesses are
positive, and the PCG solve records its tolerance, iteration count and
residual. Gaussian Coulomb kernels avoid point-charge singularities.

The Thole induced-dipole implementation remains as a comparison model and
possible complementary response, not the default ZAFF polarization.

Energy, gradient and relaxed-response Hessian--vector products are analytic.
The latter differentiates the variational stationarity equations implicitly
and solves the resulting response system with the same positive operator.
Finite differences are used only as independent regression tests. A small
system may materialize a complete analytic Hessian by applying this exact
operator to Cartesian basis vectors.

## Scalability contract

Small reference systems use the direct Gaussian operator. Promotion for
large systems requires:

- Laplace FMM Coulomb matrix-vector products;
- pair-list evaluation of local Gaussian and channel-switch corrections;
- FMM charge-response forces and Hessian-vector products from the same
  differentiated variational operator;
- direct/FMM agreement and size-consistency regression tests.

The runtime must fail closed rather than claim FMM polarization when only the
direct analytic response is available.

## Reactive and multistate boundary

The same response acts across intra- and intermolecular configurations. A
future EVB layer will combine complete ZAFF diabatic states and smooth
couplings for transition-state and reactive paths. EVB does not change the
single-state response contract.

## Consequences

- Lone pairs and other non-atomic sites are first-class response centers.
- Charge conservation is structural rather than a posteriori.
- Charge transfer vanishes continuously at dissociation.
- Reference CM5/ORACLE charges remain auditable.
- Induced dipoles are retained for validation, not silently combined with QEq.
- FMM and pair-list completion is a release gate for large polarizable systems.
- The separate `FAST_RIGID_TORSIONAL` exploration zoom disables polarization
  explicitly; this does not alter the complete ZAFF response model.
