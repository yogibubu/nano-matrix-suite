# MATRIX rc8 multi-host qualification — 2026-08-08

## Scope

The starting release revision `b35cdf8a2b8ae1858c7e33330344dcf07349c0f9`
was qualified from clean detached worktrees on the actual ORACLE Linux x86_64
and MAC-STUDIO macOS arm64 hosts. The operational MATRIX checkouts and QM job
directories were not modified.

GitHub reported no registered self-hosted runners for the repository, so jobs
that could only remain queued were not dispatched. The same qualified workflow
was executed directly on both machines. A final qualification is still
required for the eventual release commit.

## Results

| Host | Platform | Python | Registry | Native tests | Reference tests | Skips | Result |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| ORACLE | Rocky Linux 8.10, x86_64 | CPython 3.11 | 37 | 16 passed | 8 passed | 0 | qualified |
| MAC-STUDIO | macOS, arm64 | CPython 3.12 | 37 | 16 passed | 8 passed | 0 | qualified |

Both snapshots reported the requested commit, zero dirty files and a clean
`pip check`. Required native extensions loaded from the host-local isolated
environment. ORACLE's `matrix_chem._chem_native` reported the x86_64 GCC 8.5
implementation; native artifacts were not transferred between architectures.

## Reproducibility artifacts

- clean worktree on each host:
  `~/MATRIX-qualification-worktrees/b35cdf8a-20260808`
- checksummed result bundle on each host:
  `~/MATRIX-qualification-artifacts/b35cdf8a-20260808`
- dedicated ORACLE environment:
  `~/MATRIX-qualification-envs/b35cdf8a-oracle`
- integrity index: `SHA256SUMS` in each result bundle

ORACLE required a user-owned Python environment because the system CPython did
not provide `Python.h` and administrative package installation was neither
needed nor attempted. The isolated environment supplied the development
headers and produced the full native result with zero skips.
