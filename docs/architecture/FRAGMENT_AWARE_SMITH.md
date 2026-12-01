# Fragment-Aware SMITH

Date: 2026-06-26

## Contract

`matrix-fragments` owns fragment discovery and writes concrete `#FRAGMENTS`
records. GICForge consumes those records; it does not rediscover fragments.
The same package owns `#INTERACTION_CENTERS`, where bond midpoints, ring
centroids and future eta-n/H-bond centers are stored as virtual centers. These
centers are metadata over real atoms, not dummy atoms in the molecular graph.

The first implemented strategy is `CONNECTED_COMPONENTS`, which materializes:

- fragment atom lists;
- optional fragment charge and spin multiplicity, explicitly stored as
  `CHARGE` and `MULTIPLICITY` (or `UNSPECIFIED`, never inferred silently);
- geometric centers;
- deterministic local frames compatible with Gaussian rotor GICs;
- a reference fragment, chosen as the largest component.

The canonical schema is `matrix.xyz.fragments.v1`; imported
`oracle.xyz.fragments.v1` sections remain readable.  `matrix-fragments` is the
only parser/writer for this section.  SMITH/SONIC, LINK, MORPHEUS and the QM
adapters consume `FragmentRecord` objects from that shared package instead of
maintaining tool-specific row parsers.  Electronic states can be assigned with
`matrix fragments set-state molecule.xyzin F001:0:1 F002:0:1`.

## GICForge Primitive Families

When `#FRAGMENTS` has `STATUS BUILT`, GICForge adds fragment primitive
candidates before ordinary angle/torsion pruning:

- `FRAG_DISTANCE` / `FC_DIST`: distance between two fragment centers;
- `FRAG_CENTER_ATOM_DISTANCE` / `FCA_DIST`: distance between a fragment center
  and an anchor atom;
- `FRAG_TRANSLATION` / `FTRANS`: Cartesian component of a center-center
  displacement relative to the reference fragment;
- `FRAG_ORIENTATION` / `FROT`: TRIC/geomeTRIC-style exponential-map rotation
  component of a fragment local frame relative to the reference fragment frame.

When `#INTERACTION_CENTERS` has `STATUS BUILT`, GICForge also adds:

- `CENTER_ATOM_DISTANCE` / `CENTER_ATOM_DIST`: distance between a real atom and
  a virtual center defined by a bond midpoint, ring centroid, eta-n ligand
  centroid or future H-bond/contact center.

This covers atom-to-ring-center and atom-to-bond-center interactions used for
eta coordination, pi/H-bond contacts and transition-metal skeletal coordinates.
Additional tilt, torsion and frame-orientation primitives should reuse the same
center records rather than introducing separate center parsers.

These primitives are frozen in `#GIC` and available to ORACLE downstream tools.
They are serialized with `CLASS=SPECIAL_PROTECTED` and are reduced before
ordinary primitives. This prevents a stretch, bend or torsion from eliminating
an inter-fragment or atom-center coordinate that was explicitly requested by
fragment/topology state. Redundancy among special coordinates is still tested by
analytic B-matrix rank.

## Weak-Complex Policy

SMITH supports two explicit models for weakly connected complexes. The choice is
recorded in `#GIC` and printed by `matrix smith report`.

- `SPECIAL_COORDINATES` is the automatic fragment-aware default when
  `#FRAGMENTS` has been built and no graph-joining mode is requested. Each
  fragment keeps its own internal coordinates; inter-fragment motion is
  described by protected center distances, center-atom distances, translations
  and relative orientations. These coordinates are selected before ordinary
  primitives and cannot be displaced by valence stretches/bends/torsions during
  nonredundant reduction.
- `PSEUDO_BONDS` is an explicit graph-joining mode. Inter-fragment contacts are
  selected by the BDPCS3 H-bond rule first and by the closest
  inter-fragment pair as a fallback; single-fragment glycine-like bridges use
  intramolecular H-bond detection plus a compact polar-contact fallback. SMITH
  then builds ordinary stretch/bend/torsion primitives on the augmented
  construction graph. Short closure contacts may be added to complete the
  inter-fragment span, but cycles containing pseudo-bonds are not chemical
  rings and do not generate ring-puckering families. The same frozen SMITH
  contract is consumed by LINK and MORPHEUS.

Use `SPECIAL_COORDINATES` when fragment identity and relative rotations must be
kept visible, for example molecular clusters or metal/ring-center descriptions.
Use `PSEUDO_BONDS` when the desired model is a local valence-coordinate
description around a specific H-bond/contact.

`[GAUSSIAN_GIC]` exports them as Gaussian symbolic GIC expressions using
`Fragment(...)`, `XCntr/YCntr/ZCntr(...)`, Cartesian `X/Y/Z`, and the
fragment-frame `P/Q/S` plus quaternion/exponential-map construction documented
in Gaussian's GIC guide. The Gaussian text export regularizes `||Kvec||` by a
tiny constant so exactly aligned fragment frames use the same small-rotation
limit instead of producing a `0/0` expression.

## B Matrix

The Wilson B matrix is evaluated from the frozen `#GIC` section, not by
regenerating the GIC basis. For fragment-aware coordinates, ORACLE differentiates
the same scalar definitions used for the Gaussian symbolic export:

- center-center and center-atom distances;
- atom to virtual bond/ring/contact center distances;
- Cartesian center translations;
- exponential-map components of relative fragment orientation.

The backend is analytic and intentionally centralized in `matrix-smith`.
Downstream GF, MORPHEUS and refinement tools must call this service instead of
carrying their own fragment-coordinate derivatives.

## Fragment frames

The translation and rotation definitions follow the geomeTRIC/TRIC model:
fragment centers are geometric centroids, frames are
built from fragment anchor atoms, and relative orientations are expressed as the
three-component exponential map derived from the relative-orientation
quaternion. The native Python and Fortran B-matrix paths use the same analytic
definition, including the regular small-rotation limit `2*Kvec`.
