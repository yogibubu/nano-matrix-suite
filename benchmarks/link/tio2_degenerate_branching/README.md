# TiO2 degenerate order-parameter validation

This benchmark exercises symmetry-inequivalent direction selection in a true
two-dimensional unstable subspace.  The source is linear singlet TiO2 at
B3LYP/def2-SVP.  ORACLE assigns `Dinfh`; the exact Cartesian Hessian has index
two and the unstable bending pair is degenerate to well below the default
10 cm-1 clustering tolerance.

LINK restricts the parent operations to the two-mode mass-weighted subspace.
For the continuous axial group every transverse direction belongs to the same
orbit and a parent operation also exchanges its two signs.  Consequently LINK
launches one representative, not four arbitrary eigenvector/sign branches.
ORACLE independently assigns the displaced structure to `C2v`; SMITH then
constructs the complete three-dimensional vibrational SYCART chart for the
branch.  The subgroup is retained as an audit label and does not remove
non-totally-symmetric coordinates.

The production calculation converged in 13 macrosteps to a bent minimum with
an exact-Hessian index of zero.  Numerical results, provenance hashes, and the
acceptance predicates are frozen in `validation.json`.  Raw backend scratch
and cache files are intentionally excluded from version control.

Run the regression tests with:

```bash
pytest -q tests/test_matrix_link_minimum_recovery.py \
  tests/test_transition_state_branching.py \
  tests/test_link_method_manifests.py
```

The source geometry is in `source.xyz`.  Reproduction requires Gaussian and
the normal MATRIX backend configuration; use B3LYP/def2-SVP, charge 0,
multiplicity 1, an exact final Hessian, minimum recovery, symmetry lowering,
a 0.05 A maximum branch displacement, and the default 10 cm-1 degeneracy
tolerance.

The accompanying selector API also provides five safeguards used by later
branching campaigns: finite-group orbit regression (the D4 synthetic test),
an optional backend-agnostic angular anharmonic scan, analytic treatment of
linear axial groups, decomposition of accidental two-mode degeneracies, and
rigid-frame/energy deduplication of converged products. The scan is advisory:
it ranks angular sectors without replacing the exact symmetry and provenance
decision.
