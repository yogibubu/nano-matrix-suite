# Camphor--water gas-phase GA benchmark

This benchmark tests whether the SERAPH/SENTINEL GA recovers the five
camphor--water clusters assigned by microwave spectroscopy: two monohydrates,
two dihydrates, and one trihydrate. The published experimental `r0` structures
are retained only for validation and are never used as initial poses.

The model is the gas-phase cluster protocol: no CPCM, no first-shell coverage
or solvent-chain constraint, and a distant ellipsoidal wall that only prevents
dissociation. The orientation-stratified population samples the carbonyl
hydrogen-bond acceptor and accessible approach sectors, while an unguided
channel preserves unexpected dispersive motifs. The Pareto archive keeps
low-energy and experimentally distinguishable hydrogen-bond/orientation
families. Incremental growth reuses candidates from one to two and from two to
three waters, without making their preservation a hard constraint.

Run from the MATRIX root with:

```text
python benchmarks/seraph/camphor_water/run_ga.py
```

New results are written under `results_orientation`. `ga_input.json` records
the complete protocol. `experimental_targets.json` transcribes the observed
rotational constants and maps each family to the corresponding SI `r0`
geometry. Once a GA run has finished, compare it with the experimental
structures using:

```text
python benchmarks/seraph/camphor_water/compare_si_references.py \
  benchmarks/seraph/camphor_water/results_orientation/camphor_gas_phase_composition_records.json \
  benchmarks/seraph/camphor_water/results_orientation/si_comparison.json
```

GA structures pass directly to L0 single-point screening; no GFN-FF geometry
optimization is performed. The L0 optimization queue has no fixed cardinality:
all structures in a configurable L0 single-point energy window are retained,
with an optional numerical ceiling used only as an explicit resource limit.
For this benchmark the broad preoptimization window is 10 kcal/mol. Later L0
optimizations use `CalcHFFC`. Distinct L0 minima within 5 kcal/mol enter the L1
prerequisites. L1 uses
`ReadFC` only from the matching L0 checkpoint and otherwise falls back to
`CalcHFFC`, followed by PL1.

The experimental source is Perez et al., *J. Phys. Chem. Lett.* **7** (2016)
154--160, DOI 10.1021/acs.jpclett.5b02541. The reproducibility helper
`extract_si_r0_references.py` reconstructs the committed Cartesian references
from Tables S32--S36 of the freely available Supporting Information.
