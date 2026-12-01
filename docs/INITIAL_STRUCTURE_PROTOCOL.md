# MATRIX initial-structure and ZAFF0 protocol

Status: frozen, schema `matrix.oracle.initial_structure_protocol.v1`, revision
`weighted-b-lcb26-audited-ring-fallback-zaff-exocyclic-r5-2026-08`.

This protocol defines the sole starting geometry and the coherent ZAFF0 field
delivered to downstream MATRIX tools. KEYMAKER only presents and orchestrates
the workflow; it performs no scientific operation.

This document specifies the geometry-from-fragments model only. It may emit a
baseline seed for subsequent QM L1 optimization (`INITIAL-L1` mode), using L2
fragment geometries only as structural priors. The separate L1-to-PL1 model is
specified in `REFINE_STRUCTURE_PROTOCOL.md` and applies corrections to an
already optimized L1 geometry.

## 1. Constitution and preconformer geometry

1. SWITCH parses SMILES and owns atom order, constitution, formal bond orders,
   hydrogen counts, charge and multiplicity. An XYZ input preserves its atom
   order and declared provenance.
2. ORACLE queries unified LCB26 and selects local atom, bond and angle donors.
   Atom ranking uses element, graph-exact local topology, ring chemistry and
   the continuous `(CM5, Zeff_norm)` descriptor. Bond and angle ranking adds
   the corresponding Mayer order or orders. The target descriptors used at
   this stage are explicitly provisional; they bootstrap the geometry and are
   replaced by the final electronic population state.
3. A complete compatible LCB26 ring system is transferred as one block. It
   must match the element-labelled ring graph, saturated/local-unsaturated/
   delocalized class and electronic state. Its bonds, angles and endocyclic
   torsions obey the immutable microclosure limits of 0.002 angstrom, 0.2
   degrees and 0.2 degrees, respectively.
4. If no compatible complete ring donor exists, ORACLE must continue with an
   explicit `LCB26_LOCAL_PRIMITIVES_WEIGHTED_B` fallback. It may use only
   compatible local LCB26 atom, bond and angle observations; a merely
   topological but electronically incompatible whole-ring candidate is
   recorded and rejected as a coordinate donor. The fallback is accepted only
   when the SWITCH constitution is preserved and every missing local primitive
   is reported for periodic ZAFF treatment. It is never represented as an
   exact complete-ring transfer.
5. Cartesian reconstruction uses
   `matrix_chem.accuracy_ladder.backtransform_primitive_targets`, the same
   weighted Wilson-B pseudoinverse used by L1 to PL1. The redundant target
   vector is projected onto its compatible Cartesian least-squares manifold;
   raw residuals remain in the audit. Hydrogens are regenerated from the
   SWITCH constitution only after the heavy skeleton converges.
6. The complete heavy-atom graph must equal the SWITCH graph after
   reconstruction. Missing or spurious bonds are blocking errors.

## 2. Transfer reliability

Every local atom, bond and angle transfer carries one machine-readable class:

- `RELIABLE`: exact local topology, at least two effective independent donors,
  nearest descriptor distance no larger than the Gaussian bandwidth and
  dispersion inside the limits below;
- `PROVISIONAL`: chemically compatible, but sparse, distant, more dispersed or
  selected at a relaxed compatibility tier;
- `EXTRAPOLATIVE`: element-only support or no LCB26 donor; targeted QM
  validation is required.

The frozen thresholds are: effective donor count at least 2.0, descriptor
distance at most 1.0, CM5 and normalized-Zeff standard deviations at most 0.10,
bond-length standard deviation at most 0.025 angstrom and angle standard
deviation at most 2.0 degrees. Symmetry-equivalent occurrences in one LCB26
molecule count as one donor. The eight nearest independent donors receive
normalized Gaussian weights. A provisional or extrapolative result may be
constructed, as required for coverage, but the manifest must require explicit
review or QM validation.

## 3. One frozen SONIC definition and ZAFF-fast relaxation

1. ORACLE writes the preconformer topology and primitive-coordinate contract.
2. SMITH constructs the SONIC definition exactly once with separate
   exocyclic torsions. SMITH alone owns endocyclic/exocyclic classification;
   ARCHITECT and LINK must not reconstruct it.
3. ORACLE supplies paired L0 CM5 and Mayer observables for the preconformer. For
   systems larger than 60 heavy atoms, validated overlapping L0 fragments with
   unique core ownership replace the whole-molecule calculation. Up to and
   including 60 heavy atoms the whole-molecule single point is mandatory on
   every supported architecture; ORACLE uses the portable PySCF CPU executor
   and no hardware-dependent scientific fallback is permitted.
4. ARCHITECT compiles a provisional ZAFF-fast field from that coherent
   population state. Among the SMITH `TORSION` SONIC family, only coordinates
   whose central Mayer order is below 1.25 are soft.
5. LINK minimizes only those soft exocyclic SONICs with the ZAFF
   `FAST_RIGID_TORSIONAL` zoom. Every inactive SONIC is frozen. Endocyclic
   torsions, bonds and angles are never active. Acceptance requires unchanged
   constitution, maximum bond drift at most 0.002 angstrom and maximum angle
   drift at most 0.2 degrees.
6. The SONIC definition is not rebuilt after relaxation. SMITH recenters the
   same frozen primitive/GIC identities, families and coefficients on the new
   reference geometry and refreshes only reference values and primitive-B
   provenance. A frozen-identity SHA-256 gate blocks accidental
   reclassification.

## 4. Final population state and ZAFF0

The accuracy-ladder corrections remain separate. `CV` is the existing
method-independent core-valence correction and is applied unchanged. The
historical conjugation correction is exposed as `VAL` in the protocol (with
`BL1_CONJUGATION` retained for compatibility) and remains dependent on Mayer
bond order; its parameters can be reoptimized from paired L1/L2 deltas. The
`HBond` correction keeps its current perception and functional form, while
its parameters may likewise be reoptimized from the paired database. Neither
recalibration changes the stable L0/L2 CM5 or Mayer vectors in LCB26.

If ZAFF-fast changes a system of at most 60 heavy atoms, ORACLE repeats the
paired L0 CM5/Mayer calculation on the resulting Cartesian geometry. If no
coordinate changed, the preconformer calculation is already the final one and
is reused. Large systems preserve the validated overlapping-fragment
population assembly and record that it is not geometry-specific.

ARCHITECT then:

1. verifies one finite CM5 charge per atom and exact molecular-charge
   conservation;
2. requires a finite Mayer order for every perceived covalent bond;
3. recalculates all synthons from the final geometry, intrinsic CM5 charges and
   Mayer orders;
4. builds the complete diagonal ZAFF0 field, including the transferable
   ZAFF-fast torsional terms;
5. freezes the final geometry. ZAFF0 construction must not reopen or optimize
   it.

Whole-molecule and fragment populations, or population records from different
levels, must never be mixed. Raw CM5 values remain stored; H-bond/X-bond and
calibrated chalcogen-/pnictogen-/tetrel-contact response is a derived use-time
operation and never overwrites the raw population record. Every response
channel exposes separate charge-conserving polarization and charge-transfer
vectors. No uncalibrated interaction amplitude may be silently activated.

## 5. Amino-acid and peptide construction

The 20-residue registry `data/lcb26/amino_acids.json` is part of LCB26. It is
not an independent library and does not duplicate electronic records. A
peptide request MUST:

1. resolve a one- or three-letter sequence and explicit residue microstates;
2. assemble N-to-C with the C5/C7 `Ac-Gly-NH2` L2-equivalent peptide-linkage
   donors, glycine/alanine backbone environments and LCB26 side-chain donors;
3. preserve proline and every other nonaromatic ring as complete compatible
   LCB26 ring blocks whenever available;
4. apply explicit termini and regular-structure `(phi, psi, omega)` targets;
5. reconcile all transferred atom/bond/angle targets with the same weighted
   Wilson-B pseudoinverse used for ordinary molecules;
6. permit subsequent ZAFF-fast motion only in soft exocyclic torsions.

KEYMAKER only submits this request to ORACLE and reports the selected donors.

## 6. Declared-level exceptions, state identity and artifacts

Declared `L1` requests an `INITIAL_L1` seed for subsequent QM optimization;
it receives no PL1 correction at this stage. The separate L1-to-PL1 workflow
operates only on an already optimized L1 geometry. Declared `L2 valence only`
or `PL2 valence only` receives only CV. No other level silently receives those
corrections.

The workflow writes XYZ, the final ORACLE XYZIN contract, a provisional
ZAFF-fast seed field, the final `.zaff0.json`, the initial-structure audit and
the `.initial_zaff0.json` manifest. The manifest records donor identities,
weights, dispersions, reliability classes, topology and microclosure gates,
the frozen SONIC identity, LINK optimization trace, every population
calculation or fragment, geometry/field hashes and the protocol revision.
The `pipeline_scientific_state` record additionally hashes the exact LCB26
manifest, source, final geometry, paired CM5/Mayer population, PIC, frozen
SONIC and ring contracts. Every ORACLE/SMITH cache produced with this record
is accepted only when the full state hash matches; a change in any upstream
scientific input invalidates the cache independently of machine architecture.

The permanent acceptance corpus is
`tests/gold/initial_structure_protocol_v1.json`, supplemented by
`tests/test_initial_zaff0.py` and `tests/test_zaff_periodic_gold.py`. A change is
acceptable only when these tests and the relevant ORACLE/ARCHITECT/ZAFF
regressions pass.
