# CPU control and resumable full response

The existing compute selector chooses numerical backends; it does not allocate
nested CPU teams. `matrix_core.cpu_resources.CPUThreadBudget` adds that execution
policy using the existing threadpoolctl API and native Accelerate thread control.
It sets vendor environment variables before numerical imports, limits loaded
OpenMP/BLAS runtimes, rejects overcommitted declared budgets and restores scopes
on errors. Accelerate's explicit API controls the calling thread only; vendor
launch-time controls also apply to native worker calls. Physical CPU detection
uses the current Linux affinity/topology or macOS physical-core count.

Example on a verified 32-core host, for two concurrent response calculations:

```
python tools/benchmarks/compare_basis_full_fields.py Ag aug \
  --inputs /path/to/inputs --root /path/to/results \
  --compute-host VERIFIED_HOSTNAME --threads 16 --blas-threads 1 \
  --concurrent-jobs 2 --cpu-limit 32 --memory-mb 128000 \
  --pause-file /path/to/stop-after-product
```

The input layout remains `<inputs>/<metal>/<basis>/reference.fchk`, `basis.gbs`,
`geometry_fields.npz` and `<inputs>/benchmark_tools/`. Gaussian's actual checkpoint
contractions supply its AO frame. The response retains all virtual orbitals,
the same native full-response operator, damping and thresholds: GMRES 2e-10;
final unpreconditioned original-equation residual at most 1e-9. No SCF is invoked.

`matrix_pyscf.response_checkpoint.ResponseActionArchive` publishes every original
unshifted operator vector/product atomically through the existing core atomic I/O.
Content hashes, the retained orbital fingerprint, complete operator signature and
dimension protect replay. Single-writer locks cover both acquisition and the
archive. At most 64 pairs (configurable) are kept. Unreferenced files after an
interrupted publication are harmless; corrupt referenced data are rejected.

The existing Sternheimer owner uses SciPy's rank-revealing least-squares driver
to obtain an initial guess from `(A+shift I)V`, including non-Hermitian full LR.
This does not replace the complete operator or certify convergence: the original
GMRES solve and its true final residual remain mandatory. Different frequencies
reuse the same unshifted products with their own exact complex shift.

Creating the pause file requests exit status 75 at the next saved-product
boundary. Remove it and repeat the same command to resume. Accepted frequency
solutions are also written atomically. Completed fields are reused only with
matching run identity and data checksum. The current legacy in-memory jobs must
reach a qualified frequency boundary before migration; their Python bytecode
cannot be changed merely by replacing this source file.

Remote controls on Apple arm64 used the same saved Ag20/Au20 orbitals and native
operator. Twelve versus sixteen OpenMP threads, BLAS launch limit one, agreed
within 1.7e-14. Measured products took 171/157 s (Ag) and 175/162 s (Au).
These two-product controls demonstrate execution parity, not a total-job speedup;
the first product also includes warm-up. They do not justify using twelve threads
instead of sixteen. Memory was not limiting. Further numerical acquisition is
not implied by these controls.

The native electronic product was also replayed with the final runtime scope
against the saved Ag20 product: relative difference 1.7e-16, no SCF. Fourteen
remote tests cover restoration of limits, operator/source mismatches, corruption,
interrupted atomic publication, writer locks, bounded retention, non-Hermitian
warm starts and process migration preserving qualified checkpoint bytes.

The existing `RecycledShiftedResponse` has Hermitian Ritz/BFGS assumptions and is
not substituted into this non-Hermitian full-response solve. The added warm-start
helper uses existing SciPy least squares; production continues with native GMRES.
`matrix_core.atomic_io` supplies all atomic publication. Process start identity
comes from the existing `matrix_core.persistent_job` owner.

For an already-running legacy process, use
`tools/benchmarks/resume_response_after_frequency.py --compute-host ... --pid ...
--expected-command ... --directory ... --old-log ... --new-log ... -- COMMAND`.
It waits for matching orbital identity, accepted residual and completed field
arrays; it archives those bytes, checks the process identity again and migrates
that one producer. Until that boundary it leaves the original computation in
memory. It never blindly relaunches an absent process. The replacement process
rechecks accepted response vectors using the original operator. The migration
watcher itself has a single-writer lock. This is an explicit current-job handoff,
not an automatic retry or a change to the physical model.
