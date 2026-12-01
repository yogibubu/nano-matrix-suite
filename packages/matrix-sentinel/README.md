# matrix-sentinel

SENTINEL owns selection of PES points.  It provides restartable sequential,
genetic and Metropolis Monte Carlo strategies while LINK retains the frozen
active-variable contract, SONIC-to-Cartesian realization and E/G/H evaluation.

The executable is a LINK--SENTINEL v1 external driver:

```bash
matrix-sentinel request.json response.json --config strategy.json
```

or through the MATRIX CLI:

```bash
matrix sentinel run request.json response.json --config strategy.json
```

Sequential configuration:

```json
{
  "strategy": "sequential",
  "points": [[-0.1], [0.0], [0.1]],
  "points_are_displacements": true,
  "batch_size": 3
}
```

Genetic configuration:

```json
{
  "strategy": "genetic",
  "bounds": [[-0.5, 0.5], [-1.0, 1.0]],
  "preset": "coordinate-aware",
  "population_size": 24,
  "offspring_size": 18,
  "generations": 40,
  "initialization": "maximin",
  "initial_pool_factor": 20,
  "mutation_scale": 0.08,
  "mutation_probability": 0.5,
  "crossover_rate": 0.8,
  "crossover_operator": "mixed-sbx",
  "sbx_eta": 15.0,
  "islands": 2,
  "migration_interval": 10,
  "migration_size": 2,
  "early_stop_patience": 8,
  "early_stop_diversity": 0.04,
  "tournament_size": 3,
  "seed": 61453
}
```

The coordinate-aware preset reads the optional SMITH semantics carried by
LINK's active-variable contract. It distinguishes acyclic torsions, bounded
ring-puckering components and complete fragment-translation/rotation blocks;
its budget therefore follows the physical search topology rather than raw
scalar dimension. Explicit configuration values always override the preset.

The real-valued GA proposes only the initial population and subsequently only
new offspring. Parent fitness is retained, so NSGA-II elitism does not trigger
redundant electronic evaluations. LINK evaluates each batch concurrently
through `batch_workers`. Initialization may be uniform, Latin-hypercube,
low-discrepancy, torsion-grid, greedy maximin, or site-guided. Mixed simulated-binary
crossover follows the shortest arc for periodic variables and remains bounded
for ring/linear variables. Complete `FROT` triplets are initialized with the
Haar measure, crossed over by quaternion SLERP and mutated by composition with
a local rotation; they are never treated as three independent periodic
angles. Gaussian mutation wraps true periodic bounds and reflects other
bounds. Independent islands use synchronous ring migration.
Optional counter-phase mutation/crossover schedules and a joint
stagnation/diversity stop are restartable.

For intermolecular searches, `docking` is an explicit initialization
alternative (`site-guided` remains a compatibility alias). It selects a
population from a chemistry-annotated candidate pool:

```json
{
  "strategy": "genetic",
  "bounds": [[-5.0, 5.0], [-5.0, 5.0]],
  "population_size": 3,
  "initialization": "docking",
  "guided_fraction": 0.67,
  "docking_candidates": [
    {
      "values": [-2.1, 0.3],
      "site_pairs": [
        {
          "complementarity": 1.0,
          "solute_accessibility": 0.9,
          "solvent_accessibility": 1.0
        }
      ]
    },
    {"values": [2.0, -0.4], "guidance_score": 0.8},
    {"values": [0.0, 4.0], "guidance_score": 0.2},
    {"values": [4.0, 4.0], "guidance_score": 0.0}
  ]
}
```

The owner chemistry and placement components perceive acidic, basic,
electrostatic, coordination, or other complementary sites, estimate their
accessibility, realize candidate poses through LINK, and attach normalized
scores in `[0, 1]`. One pose may declare several simultaneous `site_pairs`;
this is the multifunctional docking route needed for cyclic double-contact
motifs. For a multi-contact or multi-solvent candidate, SENTINEL uses the
weakest assigned site-pair score. It balances that prior with mixed-coordinate
maximin diversity and reserves `1 - guided_fraction` of the population for
unguided exploration. Guidance affects proposals only: it is not added to the
physical energy, shell-feasibility constraint, or Pareto objectives. This
keeps the mechanism applicable to protic and nonprotic solvents and prevents
an imperfect site classification from defining the accessible search space.
It is not a mandatory stage or a separate optimizer. Uniform,
Latin-hypercube, low-discrepancy, maximin, torsion-grid, and explicit
sequential-scan alternatives remain available under the same SENTINEL
contract; intramolecular problems can therefore use grids or scans without
passing through docking.

Directional contacts can additionally use `InteractionOrientationSite` and
`orientation_stratified_population`. The site-local frame supports atomic
lobes, double-bond π axes, planar-ring faces and finite-surface sites.
Azimuthal/polar sectors are canonicalized with an explicitly declared
symmetry number, scored for steric accessibility and combined into signatures
that are invariant to permutations of equivalent solvent fragments. The
selection first considers one representative of each accessible signature,
then fills the guided quota by score and mixed-coordinate diversity; the
remaining `1 - guided_fraction` is still unguided.

This mechanism is deliberately independent of water and of labels such as
`syn` or `anti`. The caller supplies arbitrary probe-atom groups, so the same
API applies to protic, aprotic, ionic and coordination solvents as well as
adsorbates. Orientation labels are categorical niching metadata: their energy
coefficient is always zero, they do not replace solution-shell feasibility,
and an optimization is allowed to migrate between labels. CYPHER can include
`interaction_orientation_signature` among its experimental signature keys
when a spectroscopy-oriented pool should retain one representative per
basin through the L0 single-point handoff.

Composition scans can use `incremental_block_population` to seed an
`n + 1`-molecule GA from an archived `n`-molecule population. The inherited
fraction copies every earlier molecular pose exactly and appends only the new
pose block. A configurable independent fraction is retained at the larger
composition, so lineage continuity is measured without imposing the
unphysical assumption that the optimum shell must remain nested.

The checkpoint contains parents, pending offspring, archive, Pareto state,
per-island migration history, random-number state, global best point and
per-generation best/mean energy and diversity. A restart is bitwise
reproducible at a generation boundary.

These additions incorporate the genetic-search design developed by Federico
Lazzari in the collaborative `Fiorderico/SENTINEL` repository (reference
implementation commit `781ea9f`), generalized here to arbitrary MATRIX units,
bounds and LINK/SMITH/SONIC coordinate contracts.

The GA can instead construct a true nondominated Pareto front from physical
energy, named geometric features, or arbitrary scalar observables returned by
LINK:

```json
{
  "pareto_objectives": [
    {
      "name": "energy",
      "source": "physical-energy",
      "sense": "minimize",
      "scale": 0.01,
      "weight_range": [0.2, 1.0]
    },
    {
      "name": "hydrogen-bond network",
      "source": "feature:solute-water-hbonds",
      "sense": "maximize",
      "scale": 1.0,
      "weight_range": [0.2, 1.0]
    },
    {
      "name": "cavity volume",
      "source": "observable:cavity_volume_angstrom3",
      "sense": "target",
      "target": 950.0,
      "scale": 50.0,
      "weight_range": [0.1, 0.6]
    },
    {
      "name": "dipole",
      "source": "observable:dipole_magnitude_debye",
      "sense": "maximize",
      "scale": 5.0,
      "weight_range": [0.1, 0.8]
    }
  ]
}
```

NSGA-II nondomination ranks and crowding preserve the front independently of
the weights. A new weight vector is drawn inside the declared ranges for each
parent tournament, so different selection niches explore different
compromises. Objective scales only condition the weighted tournaments; they
do not change Pareto dominance. Supported sources are `energy`,
`physical-energy`, `feature-energy`, `feature:<name>`, and
`observable:<name>`. LINK accepts an `observables` scalar mapping and also
normalizes cavity volume and dipole magnitude/components into that mapping.
The complete front, objective values, front size, and selection state are
checkpointed.

For hydrogen-bonded solvent networks, a single Pareto dimension can aggregate
the existing smooth D--H...A interaction descriptor without adding it to the
physical energy:

```json
{
  "features": [
    {
      "name": "hydrogen-bond-network",
      "kind": "hydrogen-bond-network",
      "aggregation": "sum",
      "coefficient_kcal_mol": 0.0,
      "interactions": [
        {"donor": 1, "hydrogen": 2, "acceptor": 9},
        {"donor": 12, "hydrogen": 13, "acceptor": 4},
        {
          "donor": 12,
          "hydrogen": 13,
          "acceptor_ring": [1, 2, 3, 4, 5, 6]
        },
        {
          "donor": 12,
          "hydrogen": 13,
          "acceptor_pi_group": [7, 8]
        }
      ]
    }
  ],
  "pareto_objectives": [
    {
      "name": "hydrogen-bond-network",
      "source": "feature:hydrogen-bond-network",
      "sense": "maximize"
    }
  ]
}
```

`sum`, `mean`, and `strongest` reuse `hydrogen_bond_interaction_score`; the
aggregate remains a descriptor and does not become a surrogate energy.
Atom-centred and D--H...pi-centred interactions can therefore belong to the
same soft Pareto feature. `acceptor_pi_group` accepts any group of two or more
atoms: a two-atom group describes an alkene center and a group of three or more
atoms describes a planar ring center. `pi_center_hydrogen_bond_interactions`
constructs these definitions from donor--hydrogen pairs and arbitrary
pi-acceptor atom tuples. `aromatic_ring_hydrogen_bond_interactions` remains as
a backward-compatible, ring-only convenience wrapper using the legacy
`acceptor_ring` spelling. Workflows may additionally report partial sums as
diagnostic features, but no partial sum introduces a hard feasibility
threshold.

An amphoteric bridge can be retained on a separate Pareto coordinate with
`complementary-donor-acceptor`. Each motif contains one interaction donated by
the bridge and one accepted by that same bridge. The two smooth scores are
joined by a geometric mean (or explicitly by `minimum` or `product`), so one
strong contact cannot substitute for the cooperative pair. Alternative site
pairings are compared within each bridge fragment and the strongest is used;
scores from different bridge molecules can then be summed. Partner donor and
acceptor sites must be distinct, whereas the bridge donor atom may also be its
acceptor atom, as in water:

```json
{
  "name": "complementary-donor-acceptor",
  "kind": "complementary-donor-acceptor",
  "combination": "geometric-mean",
  "aggregation": "sum",
  "coefficient_kcal_mol": 0.0,
  "motifs": [{
    "bridge_atoms": [6, 7, 8],
    "partner_atoms": [1, 2, 3, 4, 5],
    "bridge_donor_interaction": {"donor": 6, "hydrogen": 7, "acceptor": 3},
    "bridge_acceptor_interaction": {"donor": 4, "hydrogen": 5, "acceptor": 6}
  }]
}
```

`complementary_hydrogen_bond_motifs` builds the admissible site pairings from
immutable fragment topology and excludes the false case in which the partner
donor atom is reused as its acceptor. Both scalar and population-batched
evaluation implement the descriptor.

The existing `solute-anchored-solvent-network-coverage` descriptor also accepts
directional H-bond interactions. In this mode, a solvent molecule contributes
only when it lies on a continuous solvent path whose two ends bind two
physically distinct solute sites. The endpoints may be donor--acceptor,
donor--donor, or acceptor--acceptor; a one-solvent path is therefore the usual
cyclic dual-role complex. With `aggregation: "minimum"`, dangling solvent
branches and solvent molecules connected to only one solute site give zero
coverage. If no directional sites exist, the descriptor retains its geometric
coordination fallback for non-protic solvents.

When LINK supplies `elements` and the isolated-fragment `covalent_bonds`, the
`automatic-hbond-pi` feature discovers N/O/S--H donors and eligible planar
5--7-member C/N/O/S cycles at every realized geometry. It is a soft descriptor:
it never changes topology or creates a pair parameter. Explicit ring lists
remain preferable when ORACLE has bond-order or aromaticity information.

Halogen bonding is available as a separate soft Pareto descriptor. An XB
interaction declares the covalent `anchor`, the halogen `halogen`, and either an
atomic `acceptor` or an `acceptor_pi_group`; its score combines X...Y distance,
the anchor--X...Y sigma-hole angle, and optional pi-face alignment. H-bond and
XB interactions may also be mixed in one network feature, while their ZAFF
energetic residuals remain independent of this geometric fitness.

An explicit XB example (a C--Br donor and an N acceptor) is:

```json
{
  "elements": ["C", "Br", "N"],
  "covalent_bonds": [[1, 2]],
  "features": [
    {
      "name": "xb-network",
      "kind": "halogen-bond-network",
      "aggregation": "sum",
      "coefficient_kcal_mol": 0.0,
      "interactions": [{"anchor": 1, "halogen": 2, "acceptor": 3}]
    }
  ],
  "pareto_objectives": [
    {"name": "XB", "source": "feature:xb-network", "sense": "maximize"}
  ]
}
```

For topology-driven production runs, replace the explicit interaction list by
`kind: "automatic-xb"`; SENTINEL then detects admissible A--X...Y contacts
from the fragment bonds and realized geometry.  The descriptor is soft and
does not alter the ZAFF Hamiltonian.

The minimal declaration is:

```json
{
  "elements": ["C", "C", "C", "C", "C", "C", "N", "H"],
  "covalent_bonds": [[1,2], [2,3], [3,4], [4,5], [5,6], [6,1], [7,8]],
  "features": [
    {"name": "hpi", "kind": "automatic-hbond-pi", "coefficient_kcal_mol": 0.0}
  ],
  "pareto_objectives": [
    {"name": "H-bond-pi", "source": "feature:hpi", "sense": "maximize"}
  ]
}
```

Realized solvent populations can be written with
`write_genetic_solvent_archive`. The archive records generation and individual
indices and is read directly by CYTHER's sampler-neutral loader. It explicitly
labels GA populations as optimization populations, not canonical samples.

Monte Carlo configuration:

```json
{
  "strategy": "monte-carlo",
  "bounds": [[-0.5, 0.5], [-1.0, 1.0]],
  "walkers": 4,
  "steps": 1000,
  "temperature_hartree": 0.001,
  "proposal_scale": 0.05,
  "seed": 61453
}
```

Wang--Landau is also available as an energy-space alternative to ordinary
Metropolis:

```json
{
  "strategy": "wang-landau",
  "ensemble": "microcanonical",
  "bounds": [[-3.141592653589793, 3.141592653589793]],
  "periodic_variables": ["phi"],
  "energy_min_hartree": -0.25,
  "energy_max_hartree": -0.05,
  "energy_bins": 200,
  "walkers": 8,
  "steps": 20000,
  "proposal_scale": 0.08,
  "flatness_fraction": 0.8,
  "flatness_check_interval": 200,
  "minimum_visits_per_bin": 5,
  "modification_schedule": "one-over-t",
  "final_log_modification_factor": 1.0e-6
}
```

The `microcanonical` form is the direct generalization of MATRIX's historical
rovibrational Wang--Landau implementation: it accumulates `ln g(E)` and accepts
with `g(E_old)/g(E_new)`. The `canonical` form additionally requires
`temperature_kelvin`; it flattens the Boltzmann-weighted energy distribution
and analytically removes the Boltzmann factor when exposing `ln g(E)`.
Independent walkers own independent biases and histograms, so their trial
geometries can be evaluated in parallel without races in the evolving DOS.
All histograms, refinement factors, counters, positions and RNG states are
checkpointed. Wang--Landau populations are exploration data; canonical
observables must be obtained by explicit DOS reweighting after convergence.
The default `one-over-t` schedule begins with the historical flat-histogram
halving rule and switches, after every bin has been visited, to the
Belardinelli--Pereyra-like inverse-visit schedule when it becomes smaller than
the current modification factor. This avoids the long-time error saturation
of pure geometric reduction. Set `modification_schedule` to `halving` for the
strict legacy behavior.

For non-covalent searches the recommended derivative-free kernel changes one
coordinate block at a time and requests only the energy:

```json
{
  "strategy": "monte-carlo",
  "proposal": "blocked",
  "bounds": [[1.8, 6.0], [-3.141592653589793, 3.141592653589793]],
  "temperatures_kelvin": [300, 450, 700, 1100],
  "replicas_per_temperature": 2,
  "swap_interval": 5,
  "steps": 1000,
  "proposal_blocks": [
    {
      "name": "fragment-distance",
      "variables": ["fragment2_r"],
      "kind": "distance",
      "scale": 0.15
    },
    {
      "name": "fragment-torsion",
      "variables": ["fragment2_phi"],
      "kind": "torsion",
      "scale": 0.25
    }
  ],
  "initialization": "jitter",
  "initial_scale": 0.05,
  "warmup_steps": 100,
  "adaptation_rate": 0.1
}
```

`variables` are labels from LINK's frozen active-variable contract; `indices`
may be used instead. Available block kinds are:

- `linear`, with aliases `distance`, `angle`, `translation`, `mode` and
  `normal-mode`: an absolute-width truncated Gaussian with the exact boundary
  Hastings correction;
- `periodic`/`torsion`: a wrapped Gaussian on an interval spanning one period;
- `log`/`positive`: a multiplicative log-normal move with its Jacobian in the
  Hastings ratio; all selected bounds must be positive;
- `rotation`/`so3`: isotropic composition of a three-component rotation vector.
- `rigid-body`/`se3`: one coupled move over three translations followed by
  three SO(3) rotation-vector components;
- `concerted`/`concerted-torsion`: a shared wrapped displacement multiplied by
  optional per-coordinate `coefficients`;
- `targeted`/`hbond-target`/`bifurcated-target`: an independence proposal
  centered on the declared `target`, with its exact forward/reverse Hastings
  ratio;
- `network`/`network-rewire`: a broad uniform independence move over a group
  of intermolecular coordinates, useful for changing hydrogen-bond topology.

Scales use the native units of their block (angstrom, radians, or the declared
mode coordinate); the log scale is dimensionless. A block can also set
`weight`, `target_acceptance`, and an optional `adaptation_group`. Blocks in
the same adaptation group share one statistically pooled scale while retaining
separate acceptance and expected-squared-jump diagnostics. Adaptation occurs
only during `warmup_steps`, then freezes. `temperatures_kelvin` or
`temperatures_hartree` enables adjacent replica exchange; `walkers`, when
specified, must equal the number of temperatures times
`replicas_per_temperature`. Parallelism is across all proposed walkers in
LINK through `batch_workers`.

The public helpers in `matrix_sentinel.multiple_try` implement exact
forward/reverse Rosenbluth sums for configurational-bias and multiple-try
kernels. `MonteCarloStrategy.override_blocked_candidate` lets an external
analytic evaluator install such a proposal, or a force/torque-biased MALA
proposal, together with its exact Hastings correction. Sampling quality is
reported through integrated autocorrelation time, effective sample size and
per-block translational/rotational ESJD rather than acceptance alone.

`matrix_sentinel.replica_exchange` owns the canonical adjacent-temperature
swap decision independently of process orchestration. It can therefore be
used by in-process walkers or by file/MPI-distributed replicas without
duplicating the statistical criterion.

For a cheaper prescreen followed by an exact target distribution, enable
two-stage delayed acceptance:

```json
{
  "delayed_acceptance": {
    "screening_calculator_id": "xtb-gfnff",
    "target_calculator_id": "xtb-gfn2"
  }
}
```

Both IDs must be calculator profiles authorized by LINK. Every candidate is
evaluated by the screening profile, while only first-stage survivors are sent
to the target profile. The second Metropolis test corrects the screening error,
so the stationary distribution is that of the target objective rather than
the surrogate. The mechanism is derivative-free and cannot be combined with
MALA. LINK evaluates each returned batch concurrently with `--batch-workers`.

A calculator profile whose backend is `zaff` uses the shared read-only ZAFF
library resolver. It runs the exact compatible ZAFF field when present and
xTB/GFN-FF otherwise. Thus a newly registered field is picked up without
changing the sampling strategy. The resolution and any fallback are retained
in each LINK point result.

For replica exchange, `"asynchronous_replica_exchange": true` rotates the
replica paired across each active neighboring temperature edge. This avoids
repeatedly favoring the same replica when several replicas share one
temperature. Together with delayed acceptance, this also load-balances the
expensive target batch because rejected screening points are never submitted.

### Initial conformer populations

Both Monte Carlo and genetic strategies accept `initialization` equal to
`latin-hypercube` (one sample in every marginal stratum),
`low-discrepancy` (randomly shifted Halton design), or `torsion-grid`. The
first two use `walkers` for MC and `population_size` for GA over all declared
bounds.
A torsional grid resolves active-variable labels directly:

```json
{
  "initialization": "torsion-grid",
  "initial_grid": [
    {"variable": "chi1", "values": [-2.0944, 0.0, 2.0944]},
    {"variable": "chi2", "values": [-2.0944, 0.0, 2.0944]}
  ]
}
```

The MC walker count or GA population size is inferred as the Cartesian product
size. Explicit `initial_points` remains available for structures generated by
an external torsional scan, CREST, or a rotamer library.

### Geometric objective features

Any SENTINEL strategy can use the common objective
`E_objective = E_backend + sum(feature contributions)`. Monte Carlo uses it in
the Metropolis test; a genetic strategy uses exactly the same value for
ranking. The checkpoint retains the physical energy, total feature
contribution, individual named feature values/contributions, and combined
objective separately. Hydrogen bonds to atoms or aromatic ring centers and
cooperative bifurcated motifs are built-in feature kinds:

```json
{
  "feature_index_base": 1,
  "features": [
    {
      "name": "NH-to-O",
      "kind": "hydrogen-bond",
      "reward_kcal_mol": 1.5,
      "donor": 1,
      "hydrogen": 2,
      "acceptor": 9
    },
    {
      "name": "NH-to-pi",
      "kind": "hydrogen-bond",
      "reward_kcal_mol": 1.5,
      "donor": 1,
      "hydrogen": 2,
      "acceptor_ring": [10, 11, 12, 13, 14, 15]
    },
    {
      "name": "bifurcated-NH",
      "kind": "bifurcated-hydrogen-bond",
      "reward_kcal_mol": 2.0,
      "combination": "geometric-mean",
      "interactions": [
        {"donor": 1, "hydrogen": 2, "acceptor": 9},
        {"donor": 1, "hydrogen": 2, "acceptor": 16}
      ]
    }
  ]
}
```

For an aromatic acceptor, the score contains the H-to-ring-centroid distance,
the D-H-centroid angle, and alignment with the ring-plane normal. A bifurcated
motif uses `geometric-mean`, `minimum`, or `product`, so its reward is large
only when all arms are geometrically present. Pair and motif parameters can
override the global distance cutoff/width, angle center/width, ring-normal
width, and strength.

For simultaneous construction of a first solvent shell, Sentinel provides two
coverage contracts. `solute-solvent-direct-coverage` requires every solvent
molecule to contact the solute directly. The more general
`solute-anchored-solvent-network-coverage` also accepts an indirect molecule
when it belongs to a solvent--solvent path whose two terminal solvent
molecules contact the solute. Equivalently, the indirect molecule must have
two internally vertex-disjoint paths to distinct directly anchored solvent
molecules. This rejects disconnected clusters, one-ended chains, and dangling
branches while accepting a doubly anchored bridge.

Both contracts validate disjoint solute and solvent atom lists. The network
contract separates `direct_interactions`, which cross the solute--solvent
boundary, from `solvent_interactions`, which connect distinct solvent
molecules. Contacts are smooth coordination scores, so the definition also
applies to nonprotic solvents; hydrogen-bond and orientational scores remain
optional chemical descriptors. The network score is the weakest maximum
bottleneck score among all solvent molecules. With the default
`required_minimum: 0.5`, any invalid member contributes a continuous deficit
to `constraint_violation`, and Deb-style constraint dominance excludes the
complete individual from the feasible Pareto front.

The soft `noncovalent-network-completeness` descriptor complements that
contract without rejecting a pose. On a `[0,1]` scale it combines the
fraction of solvent fragments with direct solute anchors, the fraction
connected to an anchor through solvent--solvent contacts, and the number of
distinct solute sites represented. An optional `target_cycle_rank` adds a
cycle-closure term for ring-like shells. It accepts the same H-bond, XB, and
smooth contact records as the other network features, so it also applies to
nonprotic solvents. SENTINEL exposes it as the Pareto objective
`feature:noncovalent-network-completeness` with `sense: maximize`; it remains
a soft topology preference and never replaces an explicitly requested hard
shell-coverage constraint.

For a soft alternative to the hard shell contract, the
`solvent-network-penalty` feature builds a graph whose vertices are the declared
covalent fragments and whose edges are geometrically active H-bond, H-bond-pi,
or contact interactions. Its value is the number of connected components minus
one. It can be included directly in the SENTINEL Pareto front with
`source: feature:<name>` and `sense: minimize`; it does not replace the hard
first-shell coverage feature when complete shell membership is required.

```json
{
  "features": [
    {
      "name": "direct-shell-coverage",
      "kind": "solute-solvent-direct-coverage",
      "coefficient_kcal_mol": 0.0,
      "required_minimum": 0.5,
      "solute_atoms": [1, 2, 3, 4],
      "solvent_molecules": [[5, 6, 7], [8, 9, 10]],
      "interactions": [
        {
          "kind": "contact",
          "atoms": [1, 5],
          "reference_distance_angstrom": 3.2,
          "exponent": 6
        },
        {
          "kind": "contact",
          "atoms": [4, 8],
          "reference_distance_angstrom": 3.2,
          "exponent": 6
        }
      ]
    }
  ],
  "pareto_objectives": [
    {
      "name": "directly bound first shell",
      "source": "feature:direct-shell-coverage",
      "sense": "maximize",
      "scale": 1.0
    }
  ]
}
```

The direct-only feature remains available for backward compatibility. A
network-aware declaration uses the following shape (the full lists normally
contain all chemically admissible atom pairs):

```json
{
  "features": [
    {
      "name": "first-shell-network",
      "kind": "solute-anchored-solvent-network-coverage",
      "coefficient_kcal_mol": 0.0,
      "required_minimum": 0.5,
      "solute_atoms": [1, 2, 3, 4],
      "solvent_molecules": [[5, 6, 7], [8, 9, 10], [11, 12, 13]],
      "direct_interactions": [
        {"kind": "contact", "atoms": [1, 5],
         "reference_distance_angstrom": 3.2, "exponent": 6},
        {"kind": "contact", "atoms": [4, 11],
         "reference_distance_angstrom": 3.2, "exponent": 6}
      ],
      "solvent_interactions": [
        {"kind": "contact", "atoms": [5, 8],
         "reference_distance_angstrom": 3.2, "exponent": 6},
        {"kind": "contact", "atoms": [8, 11],
         "reference_distance_angstrom": 3.2, "exponent": 6}
      ]
    }
  ]
}
```

A zero coefficient keeps coverage out of the scalar energy while retaining it
as an independent Pareto dimension and hard feasibility condition.
`coordination` is an alias of the same continuous contact score.

`reward_kcal_mol` is shorthand for a negative objective coefficient;
`coefficient_kcal_mol` may instead be supplied explicitly with either sign.
Feature weights may be introduced gradually and double counting can be
prevented explicitly:

```json
{
  "maximum_total_feature_kcal_mol": 4.0,
  "features": [
    {
      "name": "simple-NH-O",
      "kind": "hydrogen-bond",
      "reward_kcal_mol": 1.5,
      "exclusive_group": "NH-network",
      "schedule": {"start_cycle": 0, "ramp_cycles": 100},
      "maximum_abs_contribution_kcal_mol": 1.5,
      "donor": 1,
      "hydrogen": 2,
      "acceptor": 9
    },
    {
      "name": "bifurcated-NH",
      "kind": "bifurcated-hydrogen-bond",
      "reward_kcal_mol": 2.0,
      "exclusive_group": "NH-network",
      "interactions": [
        {"donor": 1, "hydrogen": 2, "acceptor": 9},
        {"donor": 1, "hydrogen": 2, "acceptor": 16}
      ]
    }
  ]
}
```

Only the most favorable member of each `exclusive_group` contributes.
`schedule` supports `start_cycle`, `ramp_cycles`, `end_cycle`,
`anneal_start_cycle`, and `anneal_cycles`. The latter two remove the discovery
bias gradually before production. The global and per-feature caps are applied
after scheduling. Every objective record also stores
`physical_reweight_log = E_feature/(k_B T)`; `exp(physical_reweight_log)` is the
importance weight that removes the feature bias from an observable sampled at
that temperature.

These are conformer-discovery features, not an unbiased thermodynamic energy.
Rank and refine retained structures with `physical_energies` (and preferably
an unbiased local optimization). MALA may use the physical LINK gradient as a
proposal drift while the full biased energy remains in the forward/reverse
Metropolis correction; this preserves detailed balance even when the drift is
not the gradient of the complete biased target. A complete
tryptophan-shaped configuration template is
`packages/matrix-link/examples/link_sentinel/tryptophan_mc.example.json`;
its coordinate labels and atom indices must be replaced with those of the
actual LINK contract and XYZ ordering.

The same named features also support harmonic umbrella sampling:

```json
{
  "features": [
    {
      "name": "hydration-number",
      "kind": "coordination-number",
      "pairs": [[1, 20], [1, 23], [1, 26]],
      "reference_distance_angstrom": 3.2,
      "exponent": 6
    }
  ],
  "biases": [
    {
      "kind": "umbrella",
      "variable": "hydration-number",
      "center": 2.0,
      "force_constant_kcal_mol": 4.0
    }
  ],
  "objectives": [
    {
      "name": "hydration",
      "source": "feature:hydration-number",
      "sense": "maximize"
    }
  ]
}
```

The feature name, value, bias contribution, physical energy and reweighting
factor are archived separately. The identical variable definition can be
passed to MIFUNE for umbrella sampling or well-tempered metadynamics and to
CYPHER for sampler-neutral clustering. Static umbrella energies therefore do
not become part of the reported physical potential.

### Persistent conformer archive and prefilters

Every completed transaction is written once below
`sentinel_state/objective_batches/`. `sentinel_state/conformer_archive.json`
then keeps a physical-energy-ranked, deduplicated subset:

```json
{
  "archive": {
    "periodic_variables": ["chi1", "chi2"],
    "torsion_threshold_radian": 0.25,
    "rmsd_threshold_angstrom": 0.35,
    "energy_window_kcal_mol": 25.0,
    "max_size": 256,
    "rmsd_atom_indices": [1, 2, 3, 4, 5],
    "equivalent_atom_groups": [[10, 14], [11, 13]],
    "equivalent_fragment_groups": [[[20, 21, 22], [23, 24, 25]]],
    "preserve_feature_networks": true,
    "selective_quench": {
      "backend": "GFN2-xTB",
      "max_candidates": 32,
      "energy_window_kcal_mol": 15.0
    }
  }
}
```

RMSD defaults to heavy atoms and is evaluated after Kabsch alignment.
`equivalent_atom_groups` provides explicit symmetry permutations when needed.
`equivalent_fragment_groups` additionally treats identical partners as
exchangeable. By default, geometrically similar structures with different
active feature/hydrogen-bond networks remain separate.
The archive retains all member point IDs and replaces a cluster representative
only when a lower physical energy is found. SENTINEL also writes
`hierarchical_archive.json`, grouping structures by basin, hydrogen-bond
network, and quantized intramolecular torsions. When `selective_quench` is
enabled, `quench_queue.json` contains only low-energy diverse candidates for
the parallel xTB refinement command described below.

LINK can reject broken or colliding geometries before launching a backend:

```json
{
  "geometry_filter": {
    "preserve_connectivity": true,
    "minimum_bond_ratio": 0.65,
    "maximum_bond_ratio": 1.45,
    "minimum_nonbonded_covalent_scale": 0.65,
    "penalty_energy_hartree": 1000.0
  }
}
```

Pass this object to `run_external_driver_loop(..., geometry_filter=...)`.
The supplied xTB example runner does so automatically when `geometry_filter`
is present in its SENTINEL JSON. Filtered points report zero electronic-energy
evaluations. Geometry prefilters are intended for energy-only MC/GA.
For postoptimization audits, `molecular_integrity_report` performs the same
identity-independent check on arbitrary declared fragments: it reports
stretched or compressed reference bonds and unexpected new interfragment
covalent contacts. Nonreactive workflows may reject such structures, while a
reactive workflow must opt out explicitly rather than silently interpreting a
proton transfer as an orientational basin.

The checkpoint contains a SHA-256 fingerprint of the complete strategy
configuration. A restart with changed bounds, feature weights, schedules,
archive policy, or algorithm settings is rejected.

### Selective unbiased xTB refinement

After exploration, optimize only the lowest diverse physical-energy
representatives and cluster the resulting minima:

```bash
matrix-sentinel-refine \
  run/sentinel_state/conformer_archive.json \
  run/refined \
  --workers 8 \
  --max-candidates 32 \
  --energy-window-kcal-mol 15 \
  --rmsd-threshold-angstrom 0.25
```

The output `refined_archive.json` is ranked by the unbiased final xTB energy.
Each optimization uses one OpenMP/MKL thread, while `--workers` controls
candidate-level parallelism. Charge and multiplicity are explicit CLI
options.

For integrated exploration, CYPHER applies permutation-aware RMSD before the
candidate limit. Identical fragments (for example, water molecules) and
equivalent terminal atoms share one family; every removed label permutation
is backfilled with the next physically distinct candidate. The complete raw
pool and raw-to-representative mapping are retained, and both ordered and
permutation-aware counts are reported. The same reduction is repeated after
xTB optimization.

No post-GFN2 energy cutoff is enabled by default. In particular, the L0 queue
is not truncated at 5 kcal/mol on the GFN2-xTB ordering, because a higher-level
method may reorder the minima. Postoptimization and GFN2-to-L0 energy windows
remain explicit opt-in controls for validated workflows.

Force-biased Monte Carlo uses a Metropolis-adjusted Langevin proposal (MALA).
LINK must return both the energy and the gradient projected on the active
variables:

```json
{
  "strategy": "monte-carlo",
  "proposal": "mala",
  "bounds": [[-0.5, 0.5], [-1.0, 1.0]],
  "bounds_are_displacements": true,
  "walkers": 8,
  "steps": 1000,
  "temperature_hartree": 0.001,
  "proposal_scale": 0.04,
  "drift_scale": 1.0,
  "max_drift_fraction": 0.2,
  "initialization": "jitter",
  "initial_scale": 0.02,
  "warmup_steps": 100,
  "adaptation_rate": 0.1,
  "seed": 61453
}
```

The proposal covariance is scaled by each bound width. Boundary proposals are
sampled from the corresponding truncated Gaussian, and its normalization and
the reverse Langevin transition probability are included in the Metropolis
ratio. Consequently the force bias does not change the target Boltzmann
distribution. `bounds_are_displacements` translates the supplied intervals by
the frozen active-variable reference values.

Walkers may instead start from an explicit `initial_points` array (one row per
walker); use `initial_points_are_displacements` when those rows are offsets
from the reference. For rigid complexes, coupled fragment-center limits are
declared by label:

```json
{
  "centroid_distance_constraints": [
    {
      "variables": ["water1_tx", "water1_ty", "water1_tz"],
      "minimum": 2.0,
      "maximum": 6.0
    },
    {
      "variables": ["water2_tx", "water2_ty", "water2_tz"],
      "maximum": 6.0
    },
    {
      "variables": ["water1_tx", "water1_ty", "water1_tz"],
      "relative_to_variables": ["water2_tx", "water2_ty", "water2_tz"],
      "maximum": 8.0
    }
  ]
}
```

These are hard spherical-shell walls on each FTRANS triplet. An out-of-domain
proposal is counted as an MC rejection; it is never projected onto the sphere.
`relative_to_variables` changes the constrained vector from `t_A` relative to
the fixed reference fragment to `t_A - t_B` between two mobile partners.
LINK reuses the cached energy and gradient of the unchanged walker, so a hard
rejection does not launch another QM calculation. The checkpoint records
`constraint_rejections` separately from the ordinary Metropolis acceptance.

For three or more partners, a chemical cluster constraint prevents a connected
hydrogen-bond network from evaporating even when every fragment remains inside
a broad global sphere:

```json
{
  "cluster_constraints": [
    {
      "fragments": [
        ["imidazole_tx", "imidazole_ty", "imidazole_tz"],
        ["water1_tx", "water1_ty", "water1_tz"],
        ["water2_tx", "water2_ty", "water2_tz"]
      ],
      "primary_fragment": 0,
      "maximum_radius": 4.0,
      "maximum_primary_distance": 6.0,
      "contact_distance": 3.8
    }
  ]
}
```

`maximum_radius` bounds each centroid relative to the cluster centroid,
`maximum_primary_distance` bounds every partner relative to the chosen
primary fragment, and `contact_distance` requires the centroid contact graph
to remain connected. These are hard proposal rejections and therefore do not
distort accepted coordinates by projection.

During `warmup_steps`, SENTINEL uses a diminishing Robbins-Monro update. The
default target acceptance is 0.574 for MALA, 0.44 for a scalar block and 0.234
for a multidimensional block or full random-walk Metropolis. All scales,
per-block acceptance counters and replica-swap counters are stored in the
checkpoint and frozen after warm-up; production samples therefore come from a
fixed Markov kernel. Warm-up points should be discarded from ensemble
statistics.

Strategy configuration and random-number state are checkpointed under
`sentinel_state/`; they are deliberately not added to the frozen v1 wire
envelope.

### Native ZAFF cavity populations

When the optional `matrix-sentinel[zaff]` dependency is installed,
`evaluate_zaff_cavity_population` evaluates independent MC walkers or GA
individuals through one ARCHITECT variational cavity.  It can either retain a
supplied cavity or relax center and shape for every individual.  Threaded
execution is deterministic in population order and returns physical energies,
Cartesian gradients, relaxed shapes, convergence flags, and separated energy
components.
