# TANK/ORACLE LCB26 perception contract v1

TANK is the public name of the LCB26 donor-search and geometry-assembly
capability owned by ORACLE. Keymaker invokes ORACLE and receives TANK artifacts;
Keymaker does not perform chemical matching or electronic interpolation.

For a new molecular input, ORACLE first freezes the SWITCH constitution and
perceives the supplied geometry. TANK then produces two independent proposals:

1. a CM5/Mayer proposal from enriched LCB26 records;
2. an optional geometry proposal from LCB26 geometries.

The electronic proposal is charge-conserving after a documented numerical
projection, but remains `LCB26_TRANSFERRED_PROVISIONAL` until a QM calculation
is performed on the declared geometry. Fractional Mayer orders never replace
formal connectivity.

Geometry donors follow `L2_THEN_L1`:

- L2-family records (`L2`, `PL2`, `PCS2`) are searched first;
- if they cannot complete an overlap assembly, L1 geometry-only records are
  added;
- L1 records contribute coordinates only. Their method, basis and dispersion
  are provenance, never CM5/Mayer data.

The next promotion is a converged GDV PL1 optimization. Only after that
geometry exists may ORACLE calculate the PBE0/def2-TZVP CM5 and Mayer single
point. The associated campaign covers 20 amino-acid monomers and 20 capped
one-residue dipeptide analogues. The monomers use conformations I and II; the
analogues use C5, with C7 reserved as an optional second analogue conformer.
The capped constitution is explicitly `HCO-NH-C(alpha)(R)-CO-NH2`: there are no
terminal methyl groups. All analogue seeds use a C5, all-trans backbone;
side-chain rotamers are selected by minimizing intramolecular hydrogen-bond
contacts (with terminal-OH rotation as the glycine fallback).

For the population single point, the scientific level is PBE0/def2-TZVP. On
GDV the equivalent native keywords are `PBE1PBE/def2TZVP`; this is a backend
translation, not a method or basis substitution.

The machine-readable artifacts are:

- `matrix.tank.perception_proposal.v1`;
- `matrix.tank.geometry_proposal.v1`;
- `matrix.oracle.lcb26.pl1_population_campaign.v1`.

`matrix-fragments` remains a compatibility implementation for the existing
`#FRAGMENTS` XYZ container. It is not the owner or public name of TANK.
