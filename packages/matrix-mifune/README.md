# MIFUNE

MIFUNE is the **Molecular Integrator for Flexible and Unified Nuclear
Ensembles**. It is MATRIX's independent dynamics package and is not owned by
SENTINEL, ARCHITECT/ZAFF or a particular QM program.

The current adiabatic implementation requires analytic Cartesian energy and
gradient values. It provides:

- reversible Cartesian velocity-Verlet;
- topology-independent SHAKE/RATTLE constraints with rank-aware degrees of
  freedom;
- BAOAB Langevin NVT dynamics;
- symmetric canonical stochastic velocity rescaling (CSVR);
- analytic harmonic umbrella sampling and restartable well-tempered
  metadynamics on the shared MATRIX collective-variable contract;
- boxed molecular dynamics in energy space (BXDE) with reversible velocity
  reflection and explicit energy-box promotion;
- Lie-group quaternion propagation for nonlinear rigid bodies;
- separate rigid translational and rotational BAOAB baths;
- restart-complete coordinates, momenta, quaternions and random streams;
- deterministic parallel independent trajectories;
- quantitative NVE drift, canonical-distribution, equipartition and restart
validation.

For deterministic NVE propagation, `RigidBodyCollisionGuard` can also bound the
absolute local total-energy error through
`maximum_energy_error_rate_hartree_per_atomic_time`. It reuses the existing
recursive subdivision for both energy gains and losses; the allowed error
scales with the elapsed substep, with a floating-point allowance. This control
is disabled by default and rejects use with a stochastic bath. Global energy
checks and a comparison at tighter accuracy remain necessary for a dynamical
transmission estimate.

`energy_roundoff_allowance_hartree` optionally supplies the measured absolute
evaluation noise floor. Subdivision cannot resolve errors below that floor.
Its default is zero; the machine-precision allowance remains active. A supplied
floor requires a separate global-drift check and a tighter-floor comparison.

## Collective variables and enhanced sampling

Collective variables are defined once in `matrix-chem` and retain the same
stable name in every exploration engine. The identical value can be a
SENTINEL Monte Carlo bias, a genetic Pareto objective, a MIFUNE metadynamics
coordinate, an umbrella coordinate, and a CYPHER analysis column. Current
smooth definitions include atom distances, continuous contact/coordination
numbers, and atom-centred hydrogen-bond scores.

MIFUNE wraps any analytic evaluator with
`CollectiveVariableBiasedEvaluator`. Harmonic umbrellas and Gaussian hills add
both energy and exact Cartesian gradient. Well-tempered hills are deposited
only after a complete propagated step, never during the multiple force calls
inside an integrator. Checkpoints contain all hill centres and tempered
heights; a new hill invalidates the cached state gradient before the next
step. Hill evaluation is vectorized, minimum-image aware for periodic
variables, and truncated only beyond eight Gaussian widths.

Ring-centred hydrogen-bond scores that depend on a best-fit plane remain valid
for energy-only MC and Pareto analysis. MIFUNE rejects them explicitly until
an analytic derivative of the fitted plane is supplied; it never substitutes
finite differences.

This is an executable workflow, not only a Python kernel. An initial NPZ
contains `coordinates_bohr`, `masses_electron`, and optionally velocities and
a mobile-atom mask. A JSON contract selects the integrator, shared features,
and biases:

```json
{
  "steps": 500000,
  "sample_every": 100,
  "integrator": {
    "kind": "baoab-langevin",
    "time_step_atomic": 20.0,
    "temperature_kelvin": 300.0,
    "friction_per_atomic_time": 0.001
  },
  "features": [
    {"name": "OH--O", "kind": "hydrogen-bond",
     "donor": 1, "hydrogen": 2, "acceptor": 15}
  ],
  "biases": [
    {"kind": "well-tempered-metadynamics",
     "variables": ["OH--O"], "widths": [0.08],
     "initial_height_kcal_mol": 0.20, "deposition_stride": 500,
     "temperature_kelvin": 300.0, "bias_factor": 10.0}
  ]
}
```

Run it through either installed entry point:

```console
matrix dynamics run initial.npz trajectory.npz \
  --config metadynamics.json \
  --evaluator-factory my_backend:build_evaluator \
  --checkpoint trajectory.checkpoint.json
```

`matrix-mifune run` accepts the same arguments. The evaluator factory receives
the optional `evaluator` object from the JSON and must return an analytic
MIFUNE evaluator. The trajectory NPZ stores Cartesian frames, physical and
bias energies, and the named CV series for CYPHER. The JSON checkpoint stores
the full nuclear state and all metadynamics hills; `--resume` continues both.
Each hill also records its deposition step, permitting a time-ordered
reconstruction after an interrupted run. The trajectory archive records the
exact sampled step alongside physical energy, bias energy, and named
collective variables.

Replace the metadynamics bias by
`{"kind":"umbrella","variable":"OH--O","center":0.8,
"force_constant_kcal_mol":5.0}` for a harmonic umbrella window. SENTINEL uses
the same object for Monte Carlo umbrella sampling, with physical-energy
reweighting recorded for every accepted configuration.

The architecture-neutral validation is:

```console
python tools/audit/validate_enhanced_sampling.py --output validation.json
```

It checks analytic bias forces, a known canonical umbrella distribution,
double-well barrier crossing, and bitwise restart. Disclosed arm64 macOS and
x86-64 Linux records are under `benchmarks/mifune/enhanced_sampling`.

Large-system production can require declared persistent long-range and dynamic
pair-list capabilities. Missing acceleration is rejected before the first
force call rather than silently replaced by a quadratic path. The
ARCHITECT/ZAFF adapter requests only analytic E+G, caches the compiled runtime,
uses a Verlet list for bounded Gaussian and short-range corrections, and
selects FMM for the long-range electrostatic operator when the installed
backend and system size permit it.

Production launchers must additionally execute one force preflight with the
exact Hamiltonian, system size, FMM precision and cavity settings.  The
preflight records backend selection and wall time before replicas are
created, fails if a large system selected the direct \(O(N^2)\) fallback, and
enforces a configurable latency ceiling.  Replica launch is deliberately
staggered and each process writes `initializing`, `ready`, and periodic
progress records, so synchronized startup cannot conceal a missing
acceleration dependency or leave a long calculation silent.

The trajectory runner is generic over its state. A future nonadiabatic layer
will add multiple surfaces, electronic amplitudes or density matrices,
couplings, surface hopping, mean-field propagation and decoherence as new
explicit contracts; it will not alter the present adiabatic API.
