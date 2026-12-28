# Direct electronic sampling of a frozen solution ensemble

This application uses the existing KeyMaker `solution-anharmonic-ensemble-pmm.v1`
MD and CYPHER membership. User authorization: “procedi con 100 configurazioni”.
It adds a finite direct GDV TDA-H20 sample; it does not change the trajectories,
six structural representatives, populations, electronic thresholds or PMM model.

The 4000 frames are partitioned by six clusters and four replicas. Draw a
simple random sample without replacement in each of the 24 nonempty strata,
with at least two frames per stratum. Distribute the remaining seats by largest
deficit from the proportional quota; ties use cluster/replica order. Use PCG64,
seed 20261225, and freeze the selected identities before acquiring energies.
The resulting allocations by cluster are 52, 16, 8, 8, 8, 8. Each selected frame
has weight N_cr/(4000 n_cr). All original cluster and replica populations are
preserved exactly, despite oversampling rare clusters. This is a probability
sample, distinct from the twelve median/periphery validation controls.

The selected frames F1596 and F2975 coincide with completed controls
C003_median and C006_periphery. Requalify and reuse their native checkpoints;
no duplicate electronic job is permitted. The maximum new acquisition is
therefore 98 jobs. The frozen sample contains exactly 100 unique environments.

LINK imports full native GDV states. Every solvent water retains its original
TIP3P-FB fixed charges; quantum membership is the unchanged 16-atom indole.
Use the matched fixed-geometry vacuum reference, jun-cc-pVTZ, eight singlet
TDA roots, UltraFine quadrature, SCF convergence 10 and TDA convergence 8.
H20 is specified by `PBEPBE IOp(3/76=0800002000)`. Read completed centroid
orbitals/root vectors as guesses, preserving every source checkpoint.
Require native normal termination, full state normalization, unchanged geometry,
transition-density overlap >=0.70 and assignment margin >=0.05 for La and Lb.
Failure stops further launches; native data remain available for explicit resume.

Run on verified Oracle, MAC-STUDIO and the explicitly authorized NEO host.
The execution allocation is 20, 30 and 50 configurations, respectively, with
two, two and four workers of eight threads. The frozen selection and scientific
settings remain unchanged. `execution_plan_neo.json` records this host allocation
separately from `sample_plan.json`. During queue handoff, preserve the native
GDV children and adopt their existing checkpoints/logs; never restart them.
The laptop may transfer scalar results and evaluate weighted scalar summaries.
Never renormalize an incomplete sample. Estimate conditional subsampling
uncertainty from the within-stratum sample variance with its finite-population
correction; distinguish it from MD sampling uncertainty and model error.
Weights in this application are MD populations. Quantum energetic reweighting
requires matched full QM/MM-minus-MM ground-state potential differences and is
a separate acquisition/analysis decision.

Implementation: `prepare_gdv_sample100.py`, `run_gdv_sample100.py`, and
`collect_gdv_sample100.py` under `examples/indole_explicit_solvent/`.
Frozen identities and hashes: `docs/research/mr_pbe/indole_sample100_20261225/sample_plan.json`.
