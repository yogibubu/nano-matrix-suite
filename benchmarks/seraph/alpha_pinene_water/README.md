# Alpha-pinene--water gas-phase GA benchmark

This input tests whether the SERAPH/SENTINEL GA recovers the two microwave
families of the alpha-pinene monohydrate without seeding their water poses.
The solute geometry was obtained by removing water from the published
B3LYP-D3(BJ)/Jun-cc-pVTZ anti complex. The published anti and syn complexes
are kept in `reference_anti.xyz` and `reference_syn.xyz` for validation only.

The physical model is the gas-phase cluster model: no CPCM, no first-shell
coverage, no solvent-chain constraint, and a distant ellipsoidal wall used
only to prevent dissociation. The Pareto front combines GFN-FF single-point
energy with a soft O-H...pi descriptor centered on the C2=C3 bond. The initial
population now uses the general SENTINEL orientation-stratified hybrid:
accessible azimuthal sectors around the C2=C3 axis occupy 75% of the initial
pool and an unguided space-filling channel occupies 25%. No anti or syn
reference coordinate is used for generation, so recovery of the two families
remains a blind test. The implementation receives arbitrary moving-fragment
direction atoms and is not specific to water.

Run from the MATRIX root with:

```text
python benchmarks/seraph/alpha_pinene_water/run_ga.py
```

`ga_input.json` records the complete protocol and new calculations are written
under `results_orientation`. GA candidates pass directly to
L0 single-point screening; no GFN-FF geometry optimization is performed.
The L0 optimization queue is determined by a broad 10 kcal/mol single-point
window and has no fixed cardinality; an optional maximum is only an explicit
resource ceiling. Subsequent L0 optimizations use `CalcHFFC`. Distinct L0
minima within 5 kcal/mol pass harmonic validation. L1 uses `ReadFC` only from the
matching L0 checkpoint and otherwise falls back to `CalcHFFC`, followed by PL1.

Experimental validation targets come from Hazrah et al.,
J. Phys. Chem. Lett. 16 (2025) 7359-7368, DOI
10.1021/acs.jpclett.5c01207. The SI reports 21 DFT-refined conformers within
10 kJ/mol, anti and syn at 0.0 and 3.3 kJ/mol, and experimental anti/syn
abundances of 80.1/19.9%. The shallow water-rotation coordinate means geometry
family, rotational constants, and O-H...pi orientation must be assessed
together rather than by energy alone.
