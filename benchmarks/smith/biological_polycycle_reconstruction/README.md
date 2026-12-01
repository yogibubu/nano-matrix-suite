# Large biological ring systems

This benchmark tests the same automatic SMILES-to-reconstruction workflow on
four chemically and topologically complementary large biological molecules:
paclitaxel, vancomycin, rifampicin, and erythromycin.  The input consists only
of PubChem isomeric SMILES (CIDs 36314, 14969, 135398735, and 12560).

The program embeds the molecule, perceives its graph and cycles, orders the
rings canonically, selects a target without molecule-specific atom indices,
reconstructs the affected ring block, and audits topology and stereochemistry.
The target rule selects the largest perceived ring; ties favor the ring with
the most edge-sharing ring neighbors and then canonical atom order.  A
deterministic complete Cremer--Pople displacement of norm 0.02 angstrom is
applied to that ring.

The reconstruction uses an analytic active-block Jacobian, centroid and
Eckart rotational gauges, a whole-block linear predictor, and a two-stage
constraint-weight continuation (10^3 followed by 10^5).  The topology pass
reuses one vectorized pair-distance array, while the final dense Jacobian is
assembled directly from its sparse atom support.  The aggregate JSON records
the total evaluations across both continuation stages and the wall time of the
complete reconstruction workflow for each molecule.

The panel probes distinct regimes rather than four replicas: erythromycin has
a 14-membered macrolide and two sugar rings; rifampicin combines a 24-membered
ansa ring with a fused aromatic core; paclitaxel contains a compact fused and
bridged core including an oxetane; and vancomycin is a large, multiply
cross-linked glycopeptide with sugar and aromatic rings.

Run from the repository root with:

```bash
python benchmarks/smith/biological_polycycle_reconstruction/run_validation.py
```

The companion erythromycin locality test consumes a GFN2-xTB Hessian and
gradient, constructs the analytic Wilson matrix concurrently, includes the
sparse analytic B-prime curvature term, and writes a family-ordered normalized
internal Hessian for the manuscript heat map:

```bash
python benchmarks/smith/biological_polycycle_reconstruction/analyze_hessian_locality.py --workers 8
```
