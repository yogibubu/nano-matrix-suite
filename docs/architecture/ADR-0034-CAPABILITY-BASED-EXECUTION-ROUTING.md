# ADR-0034: Capability-based execution routing

## Status

Accepted for the MATRIX migration.

## Decision

`matrix_core.host_routing` is the sole owner of execution placement. Keymaker,
simulation workflows, command-line clients and future front ends submit the
same request contract and consume a `matrix.execution-routing.v1` decision.
They may collect observations or present the result, but may not maintain a
second scoring or fallback algorithm.

Candidate identities are opaque. A name or SSH hostname never implies an
operating system, architecture, accelerator, QM program, source revision or
resource capacity. Those facts come only from the persistent MATRIX environment
and qualified `matrix.host-capability-snapshot.v1` observations.

## Placement policy

Every candidate first passes the declared scientific and runtime contract:
reachability, qualification, package and capability ownership, external
programs, native backends, supported platforms and available resources. A
missing requirement rejects the candidate; routing never substitutes a method,
backend or architecture.

The shared default policy classifies work from declarations rather than tool or
host names:

- interactive and standard work prefers the eligible local node;
- heavy work prefers an eligible remote node;
- a wall-time estimate of at least 300 seconds is heavy;
- accelerator use is heavy;
- a request consuming at least half of local CPU or memory is heavy; and
- automatic heavy work may use local capacity only when no remote qualifies.

Explicit local or remote selection is strict. Preferred names affect ranking
only among eligible candidates. Stable names are the final deterministic
tie-breaker. All rejected candidates and reasons are persisted with the
decision.

## Configuration and observation

Enabled remotes come only from `MatrixEnvironment.remote_machines`. There are
no machine-specific environment-variable fallbacks and no static host list in
the UI. Startup detects the local runtime; remote capability refresh probes each
configured node with the same generic command and stores read-only snapshots.

## Remote dispatch

The selected target is attached to the request by the scheduler. Generic remote
staging rewrites the copied request to local execution on the selected node and
retains the originating target under audit metadata. This prevents a remote
worker from dispatching the same request remotely a second time.

## Consequences

- Scientific behavior is invariant across the portable Mac, macOS compute
  nodes and Linux compute nodes.
- Real OS, architecture and backend differences remain expressible as
  capabilities and requirements.
- Adding or replacing a machine requires configuration and qualification, not
  code changes.
- An unavailable required capability produces a queued or unavailable request
  with diagnostics, never a silent scientific fallback.
