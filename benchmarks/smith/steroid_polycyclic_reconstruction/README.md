# Steroid polycyclic reconstruction

This benchmark tests the same topology-independent coupled reconstruction on a
chemically diverse series of tetracyclic hormones: 17beta-estradiol,
testosterone, progesterone, cortisol and aldosterone.  Every molecule contains
the fused 6-6-6-5 steroid nucleus, while aromaticity, unsaturation, carbonyls,
hydroxylation and the C17 side chain vary across the series.

Two targets are applied without molecule-specific tuning: a deterministic
0.04 angstrom Cremer--Pople displacement of the terminal five-membered D ring
and of the central six-membered B ring.  Ring identities are recovered from
cycle adjacency rather than fixed input indices.  Acceptance requires coupled
four-ring reconstruction, preservation of the complete bond graph and
stereochemistry, and residuals below the frozen tolerances.

The isomeric SMILES strings are from PubChem CIDs 5757, 6013, 5994, 5754 and
5839 (accessed 2026-07-22). MATRIX SWITCH interprets and seeds them in
`strict-switch` mode before the canonical GFN-FF relaxation. These structures
are reproducible topology and geometry tests, not electronic-structure minima.

Run from the repository root with:

```bash
python benchmarks/smith/steroid_polycyclic_reconstruction/run_validation.py
```

Inputs, reconstructed geometries, complete manifests and the aggregate JSON
record are retained under `data/` and `results/`.
