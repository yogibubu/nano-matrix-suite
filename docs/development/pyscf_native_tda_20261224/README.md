# Native TDA root checks with a target-sized expansion

The existing native TDA action is owned by matrix_pyscf.tda_operator; full
complex response remains owned by matrix_pyscf.damped_response. The missing
operation was a reusable native root check with an expansion proportional to
the requested roots, instead of PySCF's default minimum block of twenty.

native_tda_roots reuses the supplied converged SCF and optional Ritz vectors,
invokes the native TDA kernel, and temporarily selects MAX_SPACE_INC=None.
PySCF then uses nstates as its expansion block. It restores the private setting
and the original eigenvalue selection threshold even on failure. Calls through
this helper are serialized. Unrelated native TDA calls should run in separate
processes because the native block setting is module-global. Negative roots
are returned for diagnosis without shifting or removal. The physical operator,
requested roots, convergence thresholds and full Raman response space are
unchanged.

The contact benchmark preserves SCF arrays and model fingerprints, checks the
first resumed native action against the saved Ritz products, and reuses
qualified root results. Completed SCFs and root checks are not rerun.

Seven targeted unit tests pass. On x86-64 Linux, PySCF 2.15.1, the native solver
control in native-tda-block-control.json compares both block policies on the
same 36-dimensional symmetric synthetic operator. The maximum difference in
the first three roots is 1.21e-15 hartree, with every residual below 1e-7.
The negative lowest root remains visible. This is a solver regression control,
not a molecular spectrum validation. Reproduce with
PYTHONPATH=packages/matrix-pyscf/src python tools/benchmarks/verify_pyscf_native_tda_blocks.py.

The pyridine–Ag20/Au20 calculations have resumed from six preserved SCFs and
Ritz subspaces. Their first native-action checks and final Raman responses
are still pending; no contact intensities are claimed by this change.
