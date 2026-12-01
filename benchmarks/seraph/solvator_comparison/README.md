# SOLVATOR docking comparison

These inputs compare ORCA 6.1.1 SOLVATOR docking with the SERAPH/SENTINEL
microsolvation protocol on the resident imidazole and uracil geometries.

The benchmark driver is orchestration, not another optimization tool.
SENTINEL owns population evolution, constraint dominance, and the Pareto
archive; CYPHER owns structural clustering and the count/window representative
selection; LINK owns production geometry optimization; xTB and ZAFF provide
the declared physical evaluations. SERAPH freezes these requests and handoffs
and records their provenance.

The SOLVATOR comparison has one explicit adapter exception:
`refine_cartesian_alpb_with_zaff_wall.py` combines the external xTB
`ALPB(WATER)` gradient with the ZAFF wall in a common Cartesian objective.
This adapter is not a production SERAPH optimizer and does not create a new
public tool; native production optimizations remain LINK requests.

The controlled comparison fixes:

- water counts of 3 and 5, matching the committed sequential compatibility
  baselines;
- `FIXSOLUTE TRUE`;
- `VACUUMSEARCH TRUE`;
- GFN-FF for construction on both sides;
- `QUICKDOCK`, the documented default-equivalent SOLVATOR mode;
- one common fixed-solute rigid-solvent final refinement with GFN2-xTB,
  `ALPB(WATER)`, and the same analytic ZAFF ellipsoidal wall.

First-shell membership is not direct-contact coverage. A solvent molecule is
valid when it contacts the solute directly or belongs to a solvent--solvent
path whose two terminal solvent molecules contact the solute. The continuous
feature tests for two internally vertex-disjoint paths from an indirect
molecule to distinct direct anchors. It therefore rejects disconnected
clusters, one-ended chains, and dangling branches. Smooth contact/coordination
scores make the definition independent of hydrogen bonding and applicable to
nonprotic solvents.

Run the simultaneous arm locally with:

```text
python benchmarks/seraph/solvator_comparison/run_sentinel_ga.py
```

This uses four 32-member islands, 24 offspring per island and generation, 200
generations, seed `20260729`, and, by default, a 75:25 docking versus
space-filling initial population. Docking is only one SENTINEL initialization
provider. Set `SERAPH_BENCHMARK_INITIALIZATION_PROVIDER` to `random`,
`latin-hypercube`, `docking`, or `hybrid`; the general SENTINEL interface also
retains sequential scans and torsion grids, which are often preferable for
small intramolecular coordinate spaces. Composition scans inherit half of the
preceding population and retain half independently generated candidates. The
physical GFN-FF-plus-wall energy is always a Pareto objective. This water experiment
also declares the existing smooth hydrogen-bond-network descriptor and
anchored-network coverage as structural Pareto coordinates. They have zero
energy coefficient. CYPHER selects up to 24 objective extrema and cluster
representatives for the electronic-structure handoff.
Constraint dominance excludes incomplete shells
(`C_net < 0.5` for the frozen 2.70 Å smooth coordination definition), clashes,
and molecules outside the ellipsoid.

The SERAPH runner resolves its generation budget from two independent
requirements: at least `SERAPH_BENCHMARK_MINIMUM_POPULATION_TURNOVERS` effective
population turnovers and
`SERAPH_BENCHMARK_GENERATIONS_PER_ACTIVE_VARIABLE` generations per active
variable. The larger requirement is used, subject to
`SERAPH_BENCHMARK_MAXIMUM_GENERATIONS`; an explicitly under-budget cap fails
fast rather than silently producing a non-converged archive. The exception
`SERAPH_BENCHMARK_ALLOW_UNDERBUDGET=1` is reserved for smoke tests and is
recorded in the JSON provenance together with the effective turnover count.

The experimental profile controls the structural fitness without changing the
search protocol:

```text
SERAPH_BENCHMARK_USE_SOLVENT_CHAIN_FITNESS=0
SERAPH_BENCHMARK_USE_SOLUTE_COVERAGE_FITNESS=0
SERAPH_BENCHMARK_ENFORCE_DIRECT_SHELL=0
```

The first two switches remove the corresponding Pareto coordinates; the third
removes the hard shell-membership threshold. Features remain evaluated and
reported as diagnostics. For water the declared chain coordinate is hydrogen
bonding. Nonprotic experiments use their registered contact, coordination, or
orientational chain descriptor instead.

Two physical environment models are explicit and mutually exclusive. The
gas-phase cluster model is selected with
`SERAPH_BENCHMARK_PROFILE=gas-phase`. It forces an energy-only SENTINEL
objective, disables shell coverage and chain fitness/constraints, omits CPCM,
and places the ZAFF wall 2.5 Å beyond the solution ellipsoid as an
anti-dissociation guard only. The solution model,
`SERAPH_BENCHMARK_PROFILE=first-shell-cpcm`, forces the chain and
solute-coverage Pareto coordinates, the anchored-shell feasibility threshold,
the compact ellipsoidal wall, and analytic ZAFF CPCM with isolated
PBE0/def2-TZVP CM5 solute and water charges. The two models are implemented as
`GasPhaseClusterModel` and `SolutionFirstShellModel`; SERAPH only translates
them into owner-specific handoffs.

The resident 2-thiouracil five-water comparison, including the requested one-,
two-, and three-water intermediates, is run twice:

```text
SERAPH_BENCHMARK_CASES=2-thiouracil \
SERAPH_BENCHMARK_PROFILE=gas-phase \
python benchmarks/seraph/solvator_comparison/run_sentinel_ga.py

SERAPH_BENCHMARK_CASES=2-thiouracil \
SERAPH_BENCHMARK_PROFILE=first-shell-cpcm \
python benchmarks/seraph/solvator_comparison/run_sentinel_ga.py
```

Each composition record separates electronic, wall, CPCM-reaction, and total
physical energies and also reports wall time and structural diagnostics.

The final ensemble-retention policy is a third independent experimental
choice. It can request at most a fixed number of CYPHER-distinct minima:

```text
SERAPH_BENCHMARK_RETENTION_MODE=count
SERAPH_BENCHMARK_RETAINED_MINIMA=24
```

or retain the distinct representatives inside a physical-energy window:

```text
SERAPH_BENCHMARK_RETENTION_MODE=energy-window
SERAPH_BENCHMARK_REFINEMENT_WINDOW_KCAL_MOL=5.0
```

The two criteria are alternatives and are applied by CYPHER to the candidate
structures, after permutation-aware RMSD merging. In `count` mode no hidden
energy-window prefilter is applied; in `energy-window` mode the number of
representatives is determined by the declared energy range. The independent
`SERAPH_BENCHMARK_OPTIMIZATION_STARTS` setting is a computational candidate
budget, not an experimental retention criterion.

The production handoff does not optimize candidates with GFN-FF. GFN-FF owns
only exploration energies. CYPHER representatives retain their search
geometry and are screened by canonical L0 single points before any geometry
optimization:

```text
python benchmarks/seraph/solvator_comparison/screen_l0_candidates.py \
  uracil_gas_phase_composition_records.json l0_screen \
  --executable /path/to/gdv --workers 8
```

The screen is B3LYP/6-31+G*+D3BJ and energy-only. It ranks the untouched
geometries independently at every solvent count and writes explicit L0 then
L1 optimization queues. The legacy `gfnff-optimize` handoff remains available
only for controlled diagnostics through
`SERAPH_BENCHMARK_HANDOFF_PROTOCOL`; it is not the production default.

The matched energy-only control is run with:

```text
SERAPH_BENCHMARK_ENFORCE_DIRECT_SHELL=0 \
python benchmarks/seraph/solvator_comparison/run_sentinel_ga.py
```

It retains the same populations, objectives, initialization, clash policy,
wall, and electronic model, but removes the hard network constraint. Coverage
and hydrogen bonding remain Pareto descriptors rather than scalar-energy
terms. Previously committed energy differences predate this revised
three-objective run and must not be attributed to it.

After the external SOLVATOR output is present, refine all retained candidates
with the matched final model, reduce the optimized minima with CYPHER, and
generate the manuscript figure:

```text
python benchmarks/seraph/solvator_comparison/refine_cartesian_alpb_with_zaff_wall.py
python benchmarks/seraph/solvator_comparison/plot_cartesian_comparison.py
python benchmarks/seraph/solvator_comparison/compare_geometry_and_cm5_cpcm.py
```

The final objective is the GFN2-xTB `ALPB(WATER)` electronic energy plus the
analytic ZAFF wall energy. The solute is fixed, but all solvent Cartesian
coordinates are optimized with analytic xTB and wall gradients to the declared
gradient tolerance. The same Hamiltonian and convergence criterion apply to
SOLVATOR and every GA representative. CYPHER then merges
permutation-equivalent optimized structures and applies the declared final
count or energy window. The analysis records both construction wall time and
final-refinement wall time. Cross-machine search timings are provenance, not
hardware-normalized speedups.

The last command performs a separate production-model audit for imidazole. It
aligns the fixed solutes, assigns waters permutation-invariantly from their
oxygen positions, permits the two hydrogen labels of each water to exchange,
and reports oxygen and all-water-atom RMSDs. It then calculates isolated
imidazole and water CM5 charges at ORACLE L0 PBE0/def2-TZVP with APOC, applies
the resident continuous hydrogen-bond charge response, and evaluates
GFN2-xTB-vacuum plus the common wall plus analytic ellipsoidal CPCM. CPCM
replaces ALPB in this audit; the two continua are never added together.

The separate cavity audit:

```text
python benchmarks/seraph/solvator_comparison/benchmark_cavity_models.py
```

records xTB vacuum/ALPB process timings and the compiled fixed-charge analytic
ZAFF ellipsoidal-CPCM cost. The energies are deliberately not equated: xTB
ALPB uses self-consistent partial charges, whereas the ZAFF audit freezes CM5
solute charges and resident water-template charges. Production SERAPH will use
the native ellipsoidal CPCM; ALPB is retained here only to match SOLVATOR at
the common final level.

ORCA is licensed software and is not distributed by this repository. The
committed results record the exact externally available executable version and
the hashes of all inputs and outputs.
