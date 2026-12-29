# TRINITY retained full electronic spectrum

Public execution uses only the registered nano-MATRIX command:

```text
matrix trinity electronic-spectrum request.json --out result.json
```

The scientific owners are `matrix_trinity.electronic_spectrum`,
`matrix_pyscf.retained_spectrum` / `full_response`, and the existing
`matrix_numerics.sternheimer` recycling solver. No historical script is
imported, executed, or used as a driver. The existing Hermitian response
defaults are retained.

The request schema is `matrix.trinity.electronic_spectrum_request.v1`.
It explicitly names the compute host, retained orbital/FCHK/DF files,
checksum-bound imported actions, model, quadrature, frequencies, damping,
reference polarizability, residual tolerances, threads, memory and work budget.
The present retained-frame loader supports identical-atom closed-shell
clusters with non-SP shells, and checks the AO metric and dipole sector.
`audit`, `qualify` and `run` modes all execute through the same public tool.

`ResponseActionArchive` verifies and retains each new original action before
the next solve step. Native input arrays remain unmodified. Restart uses the
same output directory and request. The separate convergence checkpoint retains
the working spectrum, its operator fingerprint, grid and damping before the
tighter solve. Final acceptance also requires original native-kernel checks at
the grid endpoints, laser and worst residual, and the retained laser reference.
Audit and kernel qualification alone never mark a spectrum complete.

On the Ag20 production frame (82,268 X/Y variables), the first qualified
TRINITY run compared three accelerated products with saved original native
products: relative differences were 4.70e-14, 5.59e-14 and 6.25e-14. Each
accelerated complex product took about 72 seconds in the initial single-BLAS-
thread configuration. That measured timing must not be represented as a
multicore benchmark. The resumed request enables the declared 16 BLAS threads.
Its three comparisons retain the same 4.70e-14 to 6.25e-14 agreement and take
40.1, 41.9 and 42.6 seconds. Production products then take about 40--42 seconds.

The 64 original and 128 subsequent files remain intact; two original vectors
are duplicates, so the shared algebraic space contains 190 distinct pairs.
Its rank is 272 after real/imaginary splitting. Without a new physical product,
the all-frequency least-residual audit gives a maximum residual of 0.117223
(6 eV) and a laser polarizability relative error of 3.69e-6. These are warm-start
diagnostics, not a converged spectrum.

Remote qualification covers the full X/Y action against native PySCF without
SCF, crossed B exchange, dense-reference non-Hermitian solves, old Hermitian
regressions, archive checksums/locks/resumption, and registered CLI dispatch.
The scoped suite has 62 passing tests on Oracle, including the complete
two-threshold convergence/checkpoint workflow against a small independent
full-space reference. Two unrelated legacy
benchmark-migration tests require a benchmark driver not included in this
isolated deployment and are explicitly excluded, not reported as passing.
The manuscript and SI were not changed by this implementation.

## Completed production qualification

The final spectrum passes both thresholds and all four independent native
checks. The maximum final grid residual is 9.6729032625e-7; independent native
residuals at 1 eV, the laser, 5.775 eV and 6 eV are respectively 1.43825e-7,
6.99347e-8, 9.67290e-7 and 7.53538e-7. The maximum relative complex-alpha
change from the 1e-5 spectrum is 1.09108094e-7; the relative absolute absorption
profile difference is 7.33305268e-9, and resolved sampled maxima do not move.
`final-result.json` and `final-convergence-comparison.json` retain the reports.
The result's product count of 538 is the pre-validation audit snapshot;
four subsequent original-kernel evaluations bring the archived total to 542.
All original checkpoints and action files remain intact.

The registered `matrix trinity electronic-spectrum-plot` command exports only
a complete stable result and validates the data against its residual report.
It applies no fitted scale, energy shift, extra broadening or new electronic
calculation. This tool generated the manuscript figure. The qualified data
and figure were then incorporated into the paper and its convergence details
into the SI, separately from the solver implementation described above.
