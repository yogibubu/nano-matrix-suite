# MATRIX multi-host execution contract

## Scope

Keymaker schedules a scientific request against an arbitrary set of execution
nodes from the persistent MATRIX environment. A node name is only an identity:
`ORACLE`, `MAC-STUDIO` and future hosts receive no implicit operating system,
architecture, program or readiness status.

The static package contract is
`matrix.package-capability-registry.v1`. Each observed node publishes the
separate `matrix.host-capability-snapshot.v1` contract. The scheduler combines
the two only when a concrete request is submitted.

## Capability snapshot

A snapshot records:

- node name, local/remote kind and SSH host;
- observation time and reachability;
- operating system and normalized architecture;
- Python version and ABI tag;
- exact MATRIX Git commit and dirty-file count;
- package-registry schema and package count;
- successfully importable MATRIX packages, import failures and currently usable
  capabilities;
- available external programs and detected native backends; and
- CPU, memory, GPU, Neural Engine and concurrency limits.

Provider capabilities are advertised only when both their MATRIX adapter and a
corresponding executable are available. A portable package remains schedulable
without a native backend unless the request explicitly requires that backend.
Merely finding a module on disk is insufficient: snapshot creation imports each
package and records a concise error when its runtime dependencies are incomplete.

Print the local snapshot without contacting another machine:

```bash
matrix-keymaker --host-snapshot-json
matrix-gui --host-snapshot-json
python -m matrix_core.host_capabilities
```

Refresh all enabled remote nodes for an existing Keymaker project only after
the remote checkouts contain the same committed implementation:

```bash
matrix-keymaker --project-root /path/to/project --refresh-hosts
```

This is an explicit SSH operation. Merely opening Keymaker does not contact a
remote machine.

## Qualification rules

A configured remote is excluded from scheduling unless its snapshot is:

1. reachable and no more than 15 minutes old;
2. produced from `matrix.package-capability-registry.v1` with all 41 package
   definitions;
3. on the exact MATRIX commit used by the Keymaker host;
4. consistent with the operating system, architecture and Python ABI pinned
   for that node in `environment.json`;
5. from a clean remote checkout; and
6. sufficient for the request's package, capability, program, native backend,
   OS, architecture and resource requirements.

Clock skew beyond five minutes into the future also fails qualification. The
local development node may be dirty while work is in progress, but release
qualification still requires a clean checkout on every node.

An absent, invalid, stale or incompatible snapshot leaves the request queued
and records the qualification issues. There is no fallback that silently
changes a requested method, provider, architecture or native backend.

Python ABIs are node-local contracts. Keymaker may therefore orchestrate a
Python 3.13 workstation, a CPython 3.11 Linux node and a CPython 3.12 ARM64
node in one workflow. It never transfers compiled modules between them. Legacy
remote entries without expected platform fields remain readable but are
unpinned until the operator records the observed values.

## N-node scheduling

The resource scheduler reads the local node and every enabled
`remote_machines` entry in `environment.json`; it contains no fixed list of
host names. Each request may declare:

- required packages, capabilities, programs and native backends;
- supported operating systems and architectures;
- CPU cores, memory, GPUs and Neural Engine devices;
- `auto`, `local` or `remote` execution; and
- preferred target names;
- `interactive`, `standard`, `heavy` or automatically classified workload; and
- an estimated wall time used only for placement.

Keymaker infers direct owner packages from its workflow owner label and retains
explicit requirements from request options. Capacity accounting includes all
allocated/running jobs on the chosen node. The canonical
`matrix.execution-routing.v1` policy prefers local execution for interactive
and standard work and a qualified remote for heavy work. Automatic
classification marks a request heavy when its declared wall time is at least
300 seconds, when it requests an accelerator, or when its CPU or memory request
reaches half of local capacity. Eligible preferred targets win inside those
placement rules; ties are resolved from active jobs, allocated utilization and
the stable target name. Requests with no eligible capacity stay in the
priority/FIFO queue. The persistent scheduler state is
`matrix.keymaker.resource_scheduler.v3`.

The thresholds belong to `ExecutionRoutingPolicy`; they are configuration-free
defaults shared by all clients, not machine identities. A deployment may pass a
different policy explicitly, but may not branch on a hostname. Explicit
`local` or `remote` execution is strict. Automatic heavy execution may use the
local node when every otherwise suitable remote is unavailable, and the routing
decision records every rejection reason.

Every remote machine also declares `remote_root`, `qm_root`, `runtime_venv`
and `runtime_config_dir`. `remote_root` is the qualified MATRIX checkout that
contains Keymaker; `qm_root` is the independent operational area containing
the remote `matrix-submit`/`matrix-status` service and its job artifacts.
Probes and jobs activate the declared runtime and machine-local QM program
configuration, then restore the qualified checkout as `MATRIX_HOME` and
source-package path. This prevents a stale generated shell profile from
switching execution to a different checkout without mixing source files with
QM job data.

## Remote execution

Selecting a remote target now changes the execution path. Keymaker starts a
local monitor that:

1. creates an isolated job directory below the remote MATRIX checkout;
2. copies every existing file referenced by the request and rewrites those
   paths in a staged request;
3. marks the staged request local to that execution node while preserving the
   original scheduler target as audit metadata, preventing recursive dispatch;
4. activates the target's declared virtualenv and configuration, restores the
   qualified checkout and starts the owning command under `nohup`;
5. exports `MATRIX_KEYMAKER_REQUEST` and `MATRIX_KEYMAKER_OUTPUT_DIR`;
6. monitors the persistent remote PID/exit file; and
7. retrieves the complete remote job directory, localizes result-artifact
   paths and writes the expected local result.

`remote-keymaker.json`, the staged request, fetched logs and the final result
provide the audit trail. A monitor timeout never cancels the remote process.
Commands must write their primary result to the request's `expected_result`
and keep additional products inside `MATRIX_KEYMAKER_OUTPUT_DIR` so the generic
retrieval contract can collect them.

Specialized LINK and QM transports remain valid where their richer native
protocols are required. The generic transport closes the five-menu scheduler's
previous error in which a remote target was recorded but its command was still
started locally.

## Multi-architecture policy

The source commit is shared; compiled artifacts are not. ORACLE Linux and
MAC-STUDIO macOS ARM64 must build and validate their own wheelhouses and native
extensions. A request may require an architecture or native backend, but may
otherwise use the package registry's portable fallback. `.so`, `.dylib` and
architecture-specific wheels must never be transferred between nodes. The
wheelhouse v2 gate additionally rejects native-tagged wheels in which an
optional compiler failure left the extension absent.
