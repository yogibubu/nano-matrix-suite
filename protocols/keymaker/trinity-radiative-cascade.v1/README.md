# Automatic anharmonic radiative cascades

`trinity-radiative-cascade.v1` is the installed KEYMAKER protocol for a prepared
finite GVPT2 reference and previously acquired molecular derivatives. It runs
without editing a molecule-specific controller. Electronic acquisition and
construction/convergence of the molecular reference are separate upstream tasks.

## One request, automatic continuation

On Oracle or MAC-STUDIO, generate a request from the acquired field directory
(`field.npz`, `dipole.npz`) and reference directory (`reference.npz`,
`preparation.npz`):

```python
import json
from matrix_trinity.cascade_workflow import plan_cascade_request

request = plan_cascade_request(
    '/remote/acquired/case', '/remote/acquired/reference', '/remote/results/cascade',
    coordinate_id='producer-validated-common-modal-frame',
    allowed_compute_hosts=['oracle.sns.it'],
    probability_target=0.01, energy_target=0.01,
    workers=16, stage_pairs=150000, native_batch_size=4,
)
with open('cascade_request.json', 'w') as stream:
    json.dump(request, stream, indent=2)
```

The coordinate identity must come from the upstream field transformation and
common-frame qualification. Matching array shapes do not establish that identity.
The planner freezes all four file hashes. It launches no computation.

Launch through KEYMAKER on the selected compute host:

```sh
keymaker --radiative-cascade cascade_request.json
```

The owner entry point is also callable by KEYMAKER's scheduler as
`matrix_trinity.cascade_workflow.run_cascade_workflow(request)`.
`keymaker --explain-protocol radiative_cascade` exposes the installed protocol.
No shell command strings or arbitrary executable names are accepted in a request.
Host identity is checked before creating the output directory. A laptop is
rejected even if it is added to the request's host list.

## Numerical policy

1. Check fixed inputs, normalized preparation and assigned reference vectors.
   Metric derivatives must be supplied explicitly, including declared zero arrays
   for a rectilinear calculation. The retained cubic dipole coverage is that of
   the input (`D3` or `D3_repeated_model`); absent derivatives are not inferred.
2. Prepare the native coherent M+E and M operator once. Keep accepted direct
   resonances, both mixed endpoints, kinetic terms and pole-first cold remainders.
3. Determine exact tensor-parity and PT2/D3 degree zeros. Allocate sparse known
   pairs and coherent moments, with no catalog-by-catalog coverage array.
4. Select a populated unresolved source by frontier probability per new bare
   pair. Large columns progress through bounded batches, even across stages.
5. Persist each completed amplitude batch atomically. Only complete downward
   columns enter propagation. Worker pools and operator caches persist across
   stages. Partial columns remain available after interruption or a budget stop.
6. Replay restored columns and completed stages, with an independent canonical
   journal contraction and SciPy projection on distributed controls and the
   largest support. Validate probability and energy conservation.
7. Stop only when **both** first-hit probability and unresolved energy fraction
   are below their requested targets for **both** moment prescriptions.

The request records editable numerical defaults. The 1% targets are explicit
coverage choices, not field-accuracy claims. There is no default physical energy
for statistical cooling and no molecule-specific correction.

Scheduling maintains first-hit flow incrementally: each completed source releases
its current population through known descendants. Initial restoration and source
replacement use a full replay. Checkpoints compare incremental flow against the
independent full propagation, and completion is accepted only from the latter's
probability and energy balances. This changes no transition rate or target.
The matched sumanene scheduling benchmark is documented in
`docs/reports/incremental_frontier_20261031`.

## Resources and restart

`maximum_seconds` optionally limits one invocation; `maximum_new_pairs` optionally
limits new work for qualification or batch scheduling. Omit both for autonomous
continuation to the requested residuals. Exit code 0 means verified completion,
2 a reusable budget checkpoint, and 1 a reported failure. Reusing the same request
resumes the saved journal and rate columns. Changing numerical thresholds or
worker/batch settings is allowed; changing physical inputs or implementation
hashes requires explicit qualification and cannot silently reuse old results.

`memory_budget_bytes` is a process peak-RSS guard at completed batches and
restoration; it is **not** an operating-system allocation limit. The launcher
must reserve the requested memory. A guard failure retains completed files.
`maximum_work` caps individual native contractions. Scientific errors produce
`failed_checkpoint_retained`, with the diagnostic reason. They never trigger
automatic removal of a resonance or a restart from the beginning.

The v1 protocol uses its own `protocol.lock`. It refuses an existing unbound
legacy journal; it does not take ownership of an already running molecular job.
Existing production controllers and checkpoints are left unchanged.

## Statistical validation

`statistical_policy` is `validate_only`. Unqualified statistical estimates cannot
become positive source columns, count as acquired coverage, or satisfy the stop
criterion. The companion coherent residual estimator samples only missing
amplitudes around an exact acquired control, and multiplies **independent**
replica packets to avoid the bias from squaring one noisy packet. It preserves
mechanical/electrical interference in expectation and never clips negative
estimates into physical rates.

Set `sampling_validation: true` to produce a separate `sampling_validation.json`
from the largest completed source available at the first qualification stage.
`sampling_options` can set the fixed seed, replicas, draws per replica, retained
control fraction and tolerance. This diagnostic is run once per output directory;
its result never changes the exact rates or stopping criterion.

New requests use `sampling_options.control_distance: 4` and stratified sampling
for optional statistical validation. This retains all bare moment
contributions at occupation L1 distance at most four as an exact control. The
zeroth and first perturbative orders vanish beyond that distance; only the
longer second-order remainder is sampled. This preserves the direct coherent
polyad contributions more effectively than a random retained control. The
policy is numerical qualification only and changes no production rate.
For legacy random-control comparisons, explicitly supply `control_fraction`
without `control_distance`; the two controls cannot be requested together.
Repeated draws are aggregated with their multiplicities. When their union has
acquired every withheld canonical moment, the source is completed exactly
instead of retaining unnecessary sampling noise.

Qualification compares a completed held-out source, cold/C-H and 6–12 micrometre
profiles, total event rate, energy rate, negative estimated mass and sampling
uncertainty. Validation data are separate from production. A useful short test
is not a qualification of a whole-cascade approximation or of rapid IVR.
The current protocol therefore continues explicitly when statistical substitution
is unqualified.

### Whole-source online pilot

`matrix_trinity.cascade_sampling.residual_observable_diagnostics` checks an
entire estimated source without requiring its exact reference rates. It
reports total-rate and emitted-energy jackknife diagnostics, the positive
variance contribution and negative cross-estimator mass, plus yield and
normalized-profile diagnostics for the whole spectrum, C-H and 6-12 micrometres.
Replica spectra are formed before normalization, preserving correlations between
lines. An inactive band supplies no diagnostic information; dark models require
separate exact treatment. These are practical sampling diagnostics, not
finite-sample simultaneous confidence bounds.

The isolated Oracle driver in `docs/reports/full_source_sampling_20261030`
queries all missing distance-four control pairs and only the independent
residual draw union. It reuses complete saved moments, keeps its new batches
separate, and resumes after bounded acquisition. Cold pole remainders use the
same collected expression and direct exclusions as the native constructor;
restoration from packed masks currently requires explicitly zero metric
derivatives and a qualified identity modal frame. Other fields require their
full provider preparation, rather than an inferred correction.

A guarded replay checks the complete downward endpoint list and all sampling
diagnostics before writing a separate hybrid result. When an independently
acquired source becomes available, it compares rates and spectra on identical
networks. The exact production journal, stop criterion and protocol-v1 policy
remain unchanged. This pilot does not migrate a running legacy calculation or
count approximate columns as exact acquisition coverage.

## Evidence

Focused Oracle tests cover automatic completion against independent reduced
polynomial rates, complex endpoint mixing, partial-batch restart with bytewise
preservation, changed-field refusal, host refusal, catalog/CLI dispatch, and
coherent sampling identities. Numerical evidence is archived under
`docs/reports/keymaker_cascade_protocol_20261030` and
`docs/reports/coherent_cascade_sampling_20261030`.
