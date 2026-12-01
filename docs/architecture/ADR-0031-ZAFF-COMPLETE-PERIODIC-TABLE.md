# ADR-0031: ZAFF complete-periodic-table parameter resolution

- Status: accepted
- Date: 2026-08-04

## Decision

Every ZAFF compiler and consumer supports every real element, Z=1--118,
through one resident hierarchy:

1. exact molecule/fragment parameters from LCB26 when compatible;
2. continuous local donor interpolation, including GAFF2 or MM3 data when
   those catalogues contain the environment;
3. the common ZAFF periodic prior, based on period/group/block, covalent and
   UFF radii, well depth, ORACLE synthon, CM5 and Mayer observables;
4. targeted QM refinement for promotion of uncertain parameters.

GAFF, MM3 and native GFN-FF tables are data sources, not coverage authorities.
Their absence for an element never selects a private tool-specific rule. The
shared resolver is `matrix_zaff.periodic_parameters`; its finite foundational
descriptors come from `matrix_chem.topology.periodic_properties`.

Bonded gaps receive ZAFF Morse, bend and torsional priors in the established
ZAFF functional forms. Non-bonded gaps receive a periodic UFF-derived minimum
and well depth translated by the same ZAFF runtime. Parameters outside a
source table are labelled `PERIODIC_TRANSFER_REQUIRES_QM_REFINEMENT`; they are
never represented as native GAFF, MM3 or GFN-FF values.

ARCHITECT is the only compiler. ZAFF, LINK, RAMA, SENTINEL, SERAPH and other
consumers read the same compiled records or call the same public resolver; a
consumer must not carry its own element whitelist or fallback table.

## Gold standards

`tests/test_zaff_periodic_gold.py` is normative:

- 118 homonuclear diatomics exercise non-bonded and Morse construction;
- 117 non-hydrogen, non-planar four-atom chains exercise bond, bend and
  torsional construction;
- every compiled field is evaluated by the production ZAFF-fast runtime and
  must return finite energy.

Hydrogen bonded coverage is exercised by H2. The artificial homoelement chains
are parameter-coverage probes, not claims of chemical stability.

## Consequences

Adding a new high-quality parameter table improves provenance and uncertainty
but cannot change whether an element is supported. All tools see identical
fallbacks, and periodic extrapolations remain visible until LCB26 or QM data
promote them.
