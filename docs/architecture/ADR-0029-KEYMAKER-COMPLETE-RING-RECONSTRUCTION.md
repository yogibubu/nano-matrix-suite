# ADR-0029: Keymaker complete-ring reconstruction contract

## Status

Accepted.

## Decision

Complete substituted-ring reconstruction is a canonical Keymaker workflow, not
a private SMITH script. The recipe has one user-facing source, selected
ORACLE ring index, complete `N-3` Cartesian Cremer-Pople target, optional
per-angle stiffness weights and output directory.

ORACLE performs topology perception before and after reconstruction. SMITH
cuts the selected cycle and classifies each remaining connected component by
its set of selected-ring anchors. A mono-anchor component is transported as a
rigid body by the proper rotation between the old and new frames formed by the
two adjacent ring bonds. This rule applies equally to ordinary substituents,
multiple geminal substituents and the second ring of a spiro system. A
multi-anchor component belongs to a fused or bridged core and is not detached;
Keymaker instead invokes the coupled ring-system solver, which varies every
ring-block atom while preserving all internal block bonds and shared atoms.

Keymaker accepts the complete output only when all of the following hold:

- the ring reconstruction converges to the complete CP target;
- every reference ring-bond length satisfies its frozen tolerance;
- every bond in the complete molecular graph retains its reference length;
- every anchor-plus-component distance matrix is unchanged;
- independent ORACLE perception returns exactly the original bond graph.

The graphical and terminal interfaces call the same production service and
write the same `matrix.keymaker.ring_reconstruction.v1` manifest. That manifest
records the selected and protected ring atoms, each anchor and transported
component, numerical residuals, both ORACLE stages and final acceptance.

## Consequences

Substituent repositioning becomes reproducible, topology-independent and
auditable. Spiro systems are handled without breaking the second ring, while
fused and bridged systems are reconstructed as coupled blocks rather than
being falsely reduced to mono-anchor substituents.
The composed methyl-decalin and chloro-norbornane gate verifies that coupled
block reconstruction and rigid mono-anchor transport remain compatible in one
production call, including preservation of the specified stereochemistry.
Any chemically unintended rebonding is a failed workflow rather than a
geometry that silently proceeds downstream.
