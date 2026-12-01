# Persistent jobs, automatic owner evidence and scientific regression

## Persistent job identity

New `run_remote_keymaker_job` submissions use the identity-aware supervisor by
default. The explicit `persistent_identity=False` option preserves the legacy
transport for compatibility; it does not provide the new identity guarantees.
The target runtime must contain the new matrix-core module before submission.

`matrix_core.persistent_job` creates one immutable attempt identity containing a
random token, request digest, original command digest, effective argument vector,
supervisor PID and its process-start marker. A process-held exclusive lock
prevents a second supervisor from executing the same attempt. Existing identity
files are never overwritten to restart a job.

The supervisor publishes an atomic heartbeat while its child runs, propagates
termination signals to its own child group, and publishes a sealed completion
with the result digest and elapsed time. Process-start strings use a fixed
locale. Inspecting a live PID alone is insufficient: process start, the held
attempt lock and heartbeat must agree. Missing processes/reused PIDs produce
`unknown`; stale heartbeats produce `stale`; completed jobs must have matching
identity/completion tokens and intact result bytes. Heartbeat activity indicates
supervisor health, not mathematical convergence or proof of algorithm progress.

Recovery pins the identity digest and checks original/staged request bytes and
the current runtime. Collection verifies the result against the completion
digest before publishing the recovered directory. No recovery action resubmits
the scientific command. SSH failures remain transport errors, not job failure.

## Automatic owner diagnostics

The scientific entry points now emit their own metrics through
`matrix_core.owner_evidence.emit_owner_validation`:

- LINK `parallel_sycart_hessian`: finite Hessian, symmetry error and dimension.
- SATI `solve_local_potential_ground_state`: energy, residual, projection norm,
  outer-box probability and the supplied projection-loss bound.
- LOCK `run_lock_workflow`: Hermiticity error, transitions, workers and exact
  workflow gates enforced by the native workflow.

Emissions are opt-in through `OwnerEvidenceCapture`; ordinary numerical calls
remain unaffected. The capture context snapshots real declared outputs into the
registry after successful execution and binds owner-supplied exact gate texts to
the frozen plan. Exceptions prevent success evidence publication. Nested calls
keep their own scientific ownership.

```python
from matrix_core.owner_evidence import OwnerEvidenceCapture

with OwnerEvidenceCapture(
    registry, plan=plan, protocol_id="lock-rovibrational-workflow.v1",
    run_id=run_id, identity=identity,
    output_paths={"workflow_manifest": output_directory / "lock_workflow.json"},
) as captured:
    result = run_lock_workflow(request)

# captured.outputs and captured.evidence_ids feed ScientificCampaign.complete.
```

`observation_only=True` retains native diagnostics without asserting execution
of the selected full protocol. This is used for the small LINK/SATI numerical
benchmarks: one Hessian assembly or local state cannot certify independent QM,
box/grid, molecular field or spectrum accuracy. Unmapped observations do not
pass unrelated protocol gates. The full controlled LOCK workflow produces its
own actual output files and supplies all four workflow gates automatically.

## Permanent regression cases

The packaged, versioned reference
`matrix_core/data/scientific_regression_reference_v1.json` fixes these analytic
checks and their tolerances:

| Case | Expected result | Absolute tolerance |
| --- | ---: | ---: |
| LINK frozen SYCART projection of a controlled analytic Hessian | 0.5 hartree/bohr² | 1e-12 |
| SATI 1000 cm^-1 harmonic mode, finite-box ground state | 500 cm^-1 | 1e-7 |
| LOCK free internal rotor, ground level | 0 MHz | 1e-7 |
| LOCK rigid rotor, lowest J=1 level for A/B/C = 1000/700/500 MHz | 1200 MHz | 1e-7 |

```sh
scripts/reference-python -m matrix_core.scientific_regression --output /new/report-directory
scripts/reference-python -m matrix_core.scientific_regression \
  --output /new/comparison-directory --previous-report /previous/benchmark.json
```

The benchmark records elapsed time, whole-process peak memory, host, platform,
Python/NumPy/SciPy versions and numerical-library identities. Numerical checks
are enforced on every run. Time/memory ratios are enforced when a compatible
baseline report is explicitly supplied; incompatible environments do not pass
that comparison. Observed timings and process high-water memory are not resource
predictions for production molecular jobs.

The existing MATRIX CI now runs the numerical benchmark on Linux and macOS and
uploads the result as an artifact. Fixed numerical references remain versioned
in Git; CI resource reports can serve as environment-specific release baselines.
No GitHub workflow was remotely dispatched by this implementation.

## Live recovery qualification

`tools/validation/qualify_keymaker_remote_recovery.py` explicitly launches one
bounded analytic benchmark job, stops only its local monitor after one second,
then recovers the saved attempt. A 12-second recovery window in the payload
allows observation of the independent supervisor. The delay is excluded from
scientific benchmark timing. `--resume` uses the saved handle without submission.
Recovery checkpoints preserve observed states and transport errors. SSH control
multiplexing reduces repeated connection establishment during monitoring.

Both Oracle and Mac Studio passed real interruption/recovery on 2026-10-23 in
separate qualification directories. The source stage was copied directly over
SSH, with no origin access and no changes to active runtime links. Oracle also
experienced a real SSH reset and was subsequently recovered using the original
saved handle and original job identity. Dedicated job files remain available for
reproducibility.

Evidence and limits: `docs/reports/keymaker_operational_hardening_20261023/README.md`.
