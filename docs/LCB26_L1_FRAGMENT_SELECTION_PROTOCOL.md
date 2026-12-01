# LCB26 L1 fragment selection and assembly protocol

This protocol applies to every L1 leave-one-out construction. It contains no
molecule-specific donor list, identifier override, or fallback.

## 1. Target contract

SWITCH is the sole source of the target constitution. The target graph is
canonicalized and each atom receives a local attachment signature containing:

- element, formal charge, aromaticity and ring membership;
- incident bond orders and heavy-atom degree;
- implicit/explicit hydrogen count and valence state;
- ordered neighbour-element signature;
- synthon and functional-group class.

Hydrogen completion is performed before donor admissibility is tested. A
heavy-atom-only match is never sufficient to select a global donor.

## 2. Donor admissibility

Every L1 geometry is perceived with the resident MATRIX topology path and is
converted to the same SWITCH-compatible heavy graph plus explicit hydrogen
attachment data. A donor is admissible as the global seed only if it contains
at least one connected target MCS satisfying all of the following:

1. element, charge, aromaticity and bond-order labels agree;
2. internal atom valence and hydrogen counts agree;
3. every attachment atom has a compatible neighbour-element signature;
4. required target functional groups and synthon classes are represented;
5. the mapped block is connected and contains at least the minimum seed size.

Differences in hydrogen count are permitted only at a declared fragment
interface, never inside the transferred block. An interface is declared only
when the donor and target valence difference is exactly accounted for by the
missing target block; it is not inferred from Cartesian proximity.

## 3. Global donor selection

The existing MATRIX Gaussian/synthon similarity is evaluated only after the
admissibility gate. The donor with the highest global score among admissible
donors is mandatory as the first seed. The score is never replaced by a local
score, a name match, a formula match, or a target-specific preference.

The complete ranked list and the rejected-donor reasons are written to the
leave-one-out report.

## 4. MCS and supplementary blocks

SWITCH `maximum_common_connected_subgraphs` is used with the complete atom
labels above. Supplementary donors are considered only when the current
coverage leaves target atoms uncovered. They must:

- add at least one uncovered target heavy atom;
- overlap the current assembly through a connected, non-collinear block;
- satisfy the same bond, valence, synthon and ring constraints;
- have a compatible interface signature on every shared boundary atom.

The search ranks complete covers by global-donor priority, maximum exact
coverage, minimum number of supplementary fragments, and total overlap. A
candidate is rejected if it requires relabelling an already mapped atom or
overwriting an existing bond, ring, or Mayer-derived order.

## 5. Geometry and validation

The transferred block is rigid. Only uncovered blocks are placed and the
weighted Wilson-B pseudoinverse reconstructs the complete internal geometry.
Rings are immutable after transfer. ZAFF-fast is allowed only after assembly,
and only on permitted soft exocyclic torsions.

The result is accepted only if:

- every target atom is mapped exactly once;
- the heavy-atom mapping is one-to-one;
- the full SWITCH topology is isomorphic;
- bond orders, rings and interface valences agree;
- hydrogens are assigned once per attachment group;
- internal-to-Cartesian closure passes its tolerance;
- all requested RMSD, bond, angle and closure metrics can be computed through
  the verified mapping.

If any condition fails, the construction is rejected and no structure is
produced. There is no local-donor fallback and no silent donor substitution.
