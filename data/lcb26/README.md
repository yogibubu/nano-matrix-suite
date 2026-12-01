# LCB26 unified reference library

LCB26 is the single queryable MATRIX reference library.  It contains the
resident PL2 references and the completed PCS2 electronic enrichment formerly
calculated from the LCB25 geometry archive.  The historical source label is
not part of the public namespace: consumers use `LCB26:<dataset>:<id>`.

Each enriched record preserves the raw CM5 charges and Mayer bond orders,
plus ORACLE's topology audit (including the authoritative ring count),
synthon descriptors, and calculation provenance. CM5 hydrogen-bond and other
calibrated directional-contact responses are applied at use time; they never
overwrite the stable library vector. Spin densities exist only for open-shell
records and are explicitly deferred to the second radical-enrichment pass.

The separate `l1_geometries/` archive contains 628 validated optimized L1
geometries extracted on ORACLE with rDSD-PBEP86-D3(BJ) or rDSD-PBEP86-D4 and
the 3F12 basis. It is deliberately geometry-only: no L1 CM5 charges or Mayer
orders are stored. L2 is the reference for atom-mapped `Δ(L1−L2)` calibration;
the resulting parameters belong to the L1→PL1 correction model, not to
geometry-from-fragments construction.

The archive is intentionally queried through the separate
`matrix_oracle.query_lcb26_l1_geometry(...)` API (or resolved by LINK with
`dataset="L1_GEOMETRY"`). This keeps geometry-only L1 rows out of ordinary
CM5/Mayer queries and makes the absence of L1 populations explicit.

`l1_geometries/pairing_audit.json` records the conservative L1↔L2 matching
pass for the complete current import. The archive now combines validated
ORACLE, MAC-STUDIO and manuscript-SI ground-state minima. It now defines 237
certain graph pairs: 171 unique matches, 59 cases resolved by mapped-geometry
RMSD, and 7 near-identical duplicate cases resolved deterministically. The
remaining records comprise 45 formula-compatible but graph-incompatible cases
and 346 records without an L2 formula match. Every certain pair has an
explicit atom map and a recorded resolution method; no delta is inferred from
formula or name similarity alone.

`pl1_model.json` is the calibrated PL1 posterior. CV is applied first with
the method-independent `core_valence_bond_shift`; the fitted residual is then
a Gaussian in the covalent-radius/order centre for covalent bonds, or in the
scaled van der Waals-radius centre for H...A contacts. The reduced fit uses
seven covalent chemical classes (with sulfur retained in the period-aware fallback) and one shared H-bond amplitude; bond order
remains continuous in the radius interpolation and is not discretized into
single/double/triple parameter bins. Fit cutoffs and diagnostics are stored in
the JSON artifact.

The active `pl1_model.json` uses atom-wise amplitudes plus corrections based on
the electronegativity difference and on the two-partner responses
`ΔZ = Zeff - Z` (not CM5 charges). Unknown elements use a group/period trend
for the atomic amplitude. The fit uses a bounded robust reweighting of the
paired residuals; the simpler fits remain available for auditing.

The machine-readable query index is `enriched/index.json`, with a portable
SQLite mirror at `enriched/lcb26.sqlite`.  MATRIX-LINK exposes
`query_lcb26(...)`; ORACLE exposes the geometry/reference selector with the
same index.  Selectors include stable identifier, name/alias, constitutional
SMILES, formula, element set, dataset/level, charge, multiplicity, open-shell
status, atom counts and ORACLE ring count.

KEYMAKER exposes the same operation in the `LCB26 query` menu (and through
`matrix-keymaker --lcb26-query`). A query can request exact element counts,
for example `C=3,O=2`, and the menu renders a 2D PNG contact sheet of all
selected structures.

## Amino acids and peptides

`amino_acids.json` is a resident sublibrary of unified LCB26, not a second
geometry database. It defines exactly the 20 standard amino acids, supported
side-chain microstates, N/C termini, regular backbone presets and the LCB26
donors used for construction. Glycine and alanine provide backbone atom
environments, the proline entry uses the resident pyrrolidine ring, and the
L2-equivalent C5/C7 `Ac-Gly-NH2` records provide the peptide-linkage geometry.

ORACLE accepts arbitrary one- or three-letter sequences and constructs them
N-to-C. SWITCH owns constitution and hydrogen completion; ORACLE transfers
LCB26 atom/bond/angle observations, reconciles redundant internal targets
through the weighted Wilson-B pseudoinverse, and preserves complete ring
donors. Requested regular backbone torsions are explicit constraints. Only
soft exocyclic torsions may subsequently be relaxed by ZAFF-fast. KEYMAKER's
`Build peptide` action merely delegates this workflow to ORACLE.

The first entry is saccharin at PL2 (called PPCS2 in the original calculation);
its Cartesian geometry was supplied by the author. The associated experimental
DOI is retained as an independent rotational-spectroscopy reference and is not
the source of the coordinates.
ORACLE retrieval compared saccharin with 331 usable molecular records from the
332-entry LCB25 PCS2 archive. The best whole-molecule donor is 2-pyridinone,
but its combined score is only 0.3162; cytosine and uracil follow. Existing
entries supply useful carbonyl and aromatic local donors, but no close joint
donor covers the S--O, S--N and C--S block. The machine-readable ranking is in
`../../benchmarks/zaff/saccharin/lcb25_similarity.json`. Saccharin therefore
fills a measured coverage gap rather than being added only because it is
chemically interesting.

Two D-xylose conformers, `aconf00` and `aconf10`, are staged at PL2 (PPCS2 in
the supplied coordinate source). They add a saturated oxygen-containing
six-membered ring, vicinal-polyol environments and two distinct sets of
hydroxyl orientations. Their Cartesian coordinates and conformer labels were
supplied by the author; the originating electronic-structure outputs or a
permanent reference must be attached before promotion.

Six author-supplied PL2 tetrose geometries extend the staging set: two
erythrose furanoses, three threose furanoses and one acyclic erythrulose.
ORACLE confirms one five-membered C4O ring for each erythrose/threose entry and
no ring for erythrulose. The initial audits are stored with the manifest;
electronic-structure outputs or permanent references remain required before
promotion.

The erythrose labels `aconf12` and `bconf01` identify the same Cartesian
geometries already stored as the corresponding alpha-E2 and beta-1E entries;
they are recorded as PPCS2 aliases rather than duplicated files. Two
author-supplied fructose conformers, `conf34` and `conf79`, are stored as full
24-atom PL2/PPCS2 references and can be used either as complete references or
as sources of overlapping common subgraphs.

Fourteen additional author-supplied PPCS2 geometries cover glycidaldehyde, two
glycidol conformers, glycolic acid, glycolaldehyde, three glyceraldehyde
conformers, five glycerol conformers and 1,3-dihydroxyacetone. ORACLE identifies
the epoxide rings in glycidaldehyde and glycidol and confirms that the remaining
entries are acyclic; the symmetric dihydroxyacetone conformer is assigned
`C2v`. The two distinct source geometries both labelled glyceraldehyde `c,g+`
are retained as occurrences 1 and 2 rather than silently merged.

The `examples/alpha-d-glucopyranose` directory demonstrates an actual
overlap-constrained construction. Alpha-D-glucopyranose is assembled from
PPCS2 D-xylose `aconf10` and glycerol `C5`, sharing four heavy atoms. The
result covers all 12 target heavy atoms in two placement steps, has an overlap
RMSD of 0.3341 angstrom, passes the stereochemical and geometric quality gate
without warnings, and passes the final ORACLE audit. The strict XYZ is directly
readable by ORACLE and Avogadro; `assembly.json` preserves atom provenance and
the complete source-to-target mapping.

The `examples/dihydroxyacetone-leave-one-out` directory provides a blind
conformer-specific validation. The PL2 geometry of 1,3-dihydroxyacetone
`c,c` and every record with the same chemical identity are unavailable during
construction. The target SMILES and `c,c` label are fixed in advance, and the
hidden geometry is read only for final scoring. ORACLE selects an erythrulose
common subgraph; after MMFF94 relaxation both hydroxyl torsions remain cis.
The reconstruction differs from the withheld PL2 reference by 0.0740 angstrom
over heavy atoms and 0.0938 angstrom over all atoms. A deterministic
20-conformer ETKDGv3/MMFF94 baseline gives 0.0769 and 0.1570 angstrom,
respectively. The comparable heavy-atom and bond errors show that the measured
gain is concentrated in hydroxyl orientation rather than the carbon skeleton.
`tools/audit/validate_lcb26_leave_one_out.py` regenerates every artifact and records
the complete protocol.

## Layout

- `manifest.json`: immutable identity, provenance, level and coverage metadata;
- `amino_acids.json`: 20-residue/terminus/backbone-preset registry inside LCB26;
- `geometries/<level>/<id>.xyz`: portable Cartesian reference geometry;
- `examples/<name>/`: reproducible fragment constructions and ORACLE audits;
- `../../tools/audit/validate_lcb26.py`: hash, formula and manifest validator.

## Ownership and parameter construction

ORACLE owns molecular perception, ring counts, geometries selected for
fragment construction, and the CM5/Mayer/synthon observations.  ARCHITECT
consumes those immutable observations to interpolate the ZAFF-fast and ZAFF0
parameter tables.  No force-field parameters or spin-density assumptions are
silently inserted into the electronic library.

## Acceptance requirements for new LCB26 entries

An entry may be proposed for LCB26 after it has:

1. a converged L2 or PL2 geometry with method provenance;
2. a portable geometry and matching SHA256 fingerprint;
3. an ORACLE audit of topology, atom types, bond types and cycle types;
4. a documented LCB25 coverage gap or complementary-donor role;
5. independent validation appropriate to its intended geometric or
   force-field parameter use.

Similarity proposes parameter donors and exposes missing classes.  It never
authorizes automatic parameter transfer. Geometry transfer carries an
uncertainty estimate; force-field transfer additionally remains provisional
until the target Cartesian Hessian has been reproduced within the declared
tolerance.
## ZAFF parameter records

Validated ARCHITECT/ZAFF parameters are stored in `zaff/manifest.json` and
`zaff/records/`. Records are keyed by the LCB26 geometry/population hash and
are intended for runtime synthon interpolation; unlisted molecules do not
trigger a new QM calculation or molecule-specific refit.
