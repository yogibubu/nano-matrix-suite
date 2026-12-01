# ZAFF monomer reference library v1

The ZAFF manifest contains two independent collections: compiled force-field
artifacts in `entries` and immutable molecular references in `monomers`.
Presence of a monomer reference never implies that a compiled force field is
available.

Every `matrix.zaff.monomer_reference.v1` record contains, in one fixed atom
order:

- the rigid Cartesian geometry, charge, multiplicity, source and level;
- intrinsic gas-phase CM5 charges from the canonical APOC analysis;
- the complete symmetric Mayer bond-order matrix as one-based pair rows;
- one complete intrinsic atomic-synthon descriptor per atom;
- source-library, dataset and electronic-state provenance.

CM5, Mayer orders and synthons are an indivisible record. The definitive L0
state is PBE0/def2-TZVP and is analyzed by the common APOC population kernel.
Any validated electronic-structure code may supply that state; backend,
numerical grid and thresholds remain provenance, not part of the level
definition. PBE0 has one functional definition across codes, unlike the
slightly different B3LYP implementations, and def2-TZVP is the adopted
cost--accuracy compromise. This also avoids privileging a Gaussian-only FCHK
route. Noncovalent contacts,
including intramolecular hydrogen bonds, cannot alter the intrinsic charge,
covalent coordination or synthon. Environment-dependent polarization and
charge transfer are applied later and cannot retype atoms.

ARCHITECT authors records and compiled fields. The resident `matrix-zaff`
manifest is the sole default catalog; ARCHITECT deliberately has no second
bundled copy. ZAFF, LINK, SENTINEL and every other MATRIX consumer resolve the
same stored arrays through `list_zaff_monomers` or `resolve_zaff_monomer`.

The initial catalog contains the rigid monomers used by the SERAPH studies.
LCB25 and LCB26 are the geometry sources to be enriched progressively with
the same APOC CM5/Mayer and synthon contract. A geometry retains its LCB
identity; enrichment adds electronic and covalent observables without
silently replacing coordinates. Multiple geometry or electronic levels must
be separate, provenance-complete records rather than overwritten values.
