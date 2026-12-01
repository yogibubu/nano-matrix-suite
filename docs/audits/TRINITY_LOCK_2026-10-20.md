# TRINITY and LOCK audit — 20 October 2026

## Scope and repeatable procedure

The audit covers TRINITY, its Cartesian VPT2/VCI backend, perturbatively
dressed VCI (PDVCI), LOCK, and their affected KEYMAKER integration. It combines
syntax/static checks over all 222 Python modules, resolution of all 1,022
public exports, existing numerical regressions and independent new operator
checks. This is an implementation audit, not a proof of every exported
algorithm or a new molecular accuracy benchmark.

Run with the repository development Python environment:

```sh
python tools/audit_trinity_lock.py --report /tmp/trinity-lock-audit.json
```

The runner explicitly selects this checkout, binds the local scientific
benchmark namespace before pytest modifies import paths, checks public
exports, and records source SHA-256 values, versions, test selection and
results. It rejects source changes during the run. No molecular QC jobs or
remote calculations are submitted. The recorded local run is in
`benchmarks/audits/trinity_lock_2026-10-20.json`.

## Final qualification

**1,156 passed, 1 skipped, no failures** in 74.37 seconds
across 130 test modules. Source fingerprints were unchanged throughout
the run and rechecked before staging. The local compiled LOCK extension was
loaded successfully. Ruff's undefined-name/syntax checks and `git diff --check`
also passed.

## Findings and corrections

| Area | Reproduced problem | General correction / independent check |
|---|---|---|
| Dressed VCI modal integrals | Multiplying already truncated harmonic matrices gives `(P q P)^k` instead of `P q^k P`, losing intermediate ladder paths. The same issue affects ordered momentum/coordinate words. | Construct products in a padded oscillator space, then project. Padding follows the maximum word length. Gauss–Hermite integration independently checks `q^1` through `q^6` and `p q^k p`, including a one-level saved space. All saved integrals agree with the corresponding submatrices of a larger space. |
| Dressed VCI / grouped VCI / modal MCSCF | Hermitian diagonalizers could consume non-Hermitian Hamiltonians without an explicit input gate. | A shared sparse/dense validation rejects nonfinite or non-Hermitian Hamiltonians before diagonalization. Tests cover all three solver entrances. General non-Hermitian property operators remain representable. |
| Dressed selection controls | NaN thresholds or fractional iteration/root controls could pass validation. | Require finite thresholds and genuine integer counts; regression checks invalid inputs. |
| Scalar HDCPT2 | Forming `v*v` first can overflow/underflow even when the final pair shift is representable; evaluating a zero-weight perturbative term can create `0*inf`. | Evaluate the DC term in dimensionless scaled variables and the weighted PT contribution only when needed. Preserve the original switching model and exact-degeneracy convention. Extreme-scale and sign-reversal regressions supplement the existing effective-X and resonance tests. |
| Feshbach diagnostics | A complete resolvent inverse was constructed; invalid/duplicate P/Q indices were accepted; the empty-Q return omitted the specified imaginary broadening. | Apply the resolvent to coupling columns with linear solves, validate partitions and finite Hermitian inputs, and use one spectral-energy convention. Complex-matrix checks compare both Sigma and its derivative against an independent inverse calculation. |
| LOCK adaptive diagonalization | A materialized matrix-free action was silently symmetrized, potentially hiding an assembly error. | Validate before numerical symmetrization; explicit matrices receive the same gate. Regression rejects an asymmetric action and nonfinite/asymmetric dense input. |
| LOCK restart | Malformed completed records, foreign keys and JSON NaN values could be reused. | Validate saved record structure, key membership and finite JSON data before resuming. Existing deterministic/parallel restart tests remain in the suite. |
| TRINITY isotope / KEYMAKER | The approved TRINITY manifest pointed to a GUI-owned implementation, violating the ownership check and blocking the whole protocol library. | Move the scientific service to TRINITY and retain GUI compatibility imports. Manifest revision 1.0.1 and the frozen registry fingerprint explicitly record the ownership correction; the prior library fingerprint remains recognized for provenance. No ownership gate is relaxed. |
| Molecular regression collection | A malonaldehyde benchmark imported the removed `matrix_smith.survibfit` namespace. | Import the existing coordinate-kernel symmetry service; no molecular model or numerical parameters are changed. |

The modal MCSCF failure-path regression now includes a mixed quartic term:
the previous nearly quadratic fixture became stationary after correcting its
integrals. The requirement to reject an unconverged basis and its tolerance
are retained.

## Scientific interpretation and retained limits

- **Dressed VCI:** the production selected solver uses a Hermitian second-order
  external-space correction and consistently dressed properties. The explicit
  energy-dependent `feshbach_self_energy` API is diagnostic; it is not an
  iterative nonlinear production eigenproblem. The audit does not silently
  replace one model with the other.
- **HDCPT2:** the scalar pair-additive energy/effective-X solver and the new
  unitary SAM normal form are distinct, explicitly labelled models. An
  effective X matrix alone does not uniquely specify wavefunctions or
  transformed transition operators. The unitary solver uses the full supplied
  F3/F4/G1/G2 tensors and its specified completion.
- **Signed quartics:** negative local quartic coefficients are legitimate
  perturbative data. Normal-form calculations do not claim that the local
  Taylor potential is globally confining. The direct quartic variational path
  remains an explicit comparison with its own domain restrictions.
- **Symmetry and state tracking:** existing tests exercise degenerate spans,
  non-Abelian examples, phases, operator conventions and contracted states.
  No molecule-specific state permutation, empirical coefficient or frequency
  adjustment is added by this audit.
- **Convergence:** finite-basis, residual, overlap and boundary diagnostics are
  retained. They do not prove convergence at arbitrary excitation or certify
  an infinite-temperature partition function. Imported old harmonic modal
  archives must be regenerated to benefit from corrected high-order integrals;
  raw DVR and QC archives are not rewritten.
- **Qualification:** local numerical regressions do not establish universal
  BELGI/CALPGM/ERHAM equivalence or new experimental accuracy claims. This run
  uses the local compiled LOCK backend; no new Linux/macOS CI, remote host
  qualification or expensive spectroscopic refit is implied.

Raw QC outputs, existing molecular evidence and manuscripts are preserved.

## Wider integration findings outside the modification scope

Follow-up: the eight integration findings and the additionally authorized
intramolecular-contact check are addressed in
[the closure report](TRINITY_LOCK_SMITH_CLOSURE_2026-10-20.md). The findings
below are retained as the historical record of this initial audit.

An exploratory run expanded selection to every test file mentioning the four
packages (145 files): **2,145 passed, 8 failed, 1 skipped, 290.19 s**. It also
selected the entire SMITH, general CLI and GUI suites. This exploratory run
was not a frozen-source qualification; the dedicated report above records the
final unchanged source snapshot.

The eight failures were inspected:

1. `test_keymaker_window_reveals_link_backend_and_authorization_path` still
   expects the old SONIC button wording; the UI displays ESALC.
2. `test_trinity_optimize_gf_runs_optimizer_and_gf` expects an eight-decimal
   XYZ substring; the output contains the correct geometry with twelve decimals.
3. `test_smith_parallel_oracle_perceptions_match_serial_contract` cannot spawn
   a Python main script named `<stdin>`. This is a test-launch issue; the
   dedicated audit runs from a real guarded script.
4. `test_gicforge_symmetrizes_hcooh_nh3_minimum_contact_chart_as_cs` observes a
   different pseudobond from its expected pair.
5. The formic-acid/ammonia member of
   `test_gicforge_cs_fragment_projector_preserves_family_quotas_and_rank`
   fails the interfragment chart global rank gate.
6. `test_gicforge_benzene_d6h_projector_symmetrizes_ring_puckering` fails its
   expected puckering-coordinate condition.
7. `test_default_aromatic_out_of_plane_salcs_use_b_row_symmetry_closure`
   fails its expected coordinate condition.
8. The cyclohexane member of
   `test_ring_phase_count_periodicity_and_reference_values` fails its expected
   ring-phase condition.

No SMITH implementation, general GUI or CLI expectation was changed to hide
these findings. In particular, passing the TRINITY/LOCK audit does **not**
certify automatic coordinate generation for these SMITH cases. Resolving those
coordinate-generation findings is separate work, and is needed before claiming
that the whole nano-MATRIX pipeline is qualified for every such structure.

The first combined export-check/test launch also exposed native-runtime
initialization ordering: importing the full public API before pytest's bootstrap
allowed Numba to initialize before the suite selected its documented `workqueue`
threading layer, and the parallel PDVCI scoring test crashed. The audit runner
now sets that test-runtime default before importing scientific modules, as the
repository test bootstrap requires. It does not change production threading
globally or replace the parallel test with a serial test. The final report must
have a zero test exit status and unchanged source hashes; failed exploratory
launches are not qualification evidence.
