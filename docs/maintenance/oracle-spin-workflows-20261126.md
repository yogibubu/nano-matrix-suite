# ORACLE spin workflows and sparse response — 26 November 2026

This implements the five requested follow-up improvements. No parameter refit,
Fukui acquisition, publication or GitHub push is included. Numerical work runs
only on verified `oracle.sns.it` (Linux x86_64); the laptop performs source,
static and import/parser inspection.

## Following unstable solutions

`evaluate(xyz, follow_instability=True)` first qualifies local collinear
fixed-Nalpha/Nbeta stability. A certified negative mode supplies physical
spin-channel guesses through orbital rotations and, for fractionally occupied
degenerate blocks, bounded occupation changes. Counts and occupation bounds
are preserved. Candidate SCFs start with linear damping so DIIS cannot simply
return them to the unstable symmetric stationary root.

The default budget is at most four candidate SCFs over two following stages.
`relax_instability(..., maximum_trials=..., maximum_steps=..., step_size=...)`
exposes the bounded budget and can reuse a previously calculated result.
Only a converged candidate with lower free energy is accepted. Every attempt,
energy and final stability status is recorded in `electronic_quality`.
Exhausting the budget never labels a remaining unstable solution stable.

This is local collinear relaxation in one spin sector. It does not establish
spin-flip stability or a global spin ground state. Sparse-reference stability
analysis still uses a separately budgeted canonical diagnostic workspace;
that diagnostic is distinct from the new fully sparse AO CPSCF path below.

## Metric-preserving geometry guesses

A reused calculator transports its previous two-channel density to a nearby
geometry in the same indexed atom/AO gauge. Dense guesses use the symmetric
Lowdin metric map; sparse guesses reuse orthogonal projectors with the new
orthogonalizer. Electron counts are checked. Eligibility requires the same
indexed atoms and maximum atomic displacement no larger than 0.3 Angstrom.
This is not a rigid-rotation or atom-permutation matching algorithm.

`reuse_density=False` disables transport. `load_geometry_reference(path)`
loads a completed, verified SCF checkpoint as a guess source across processes;
it does not reuse its observables at a different geometry. Checkpoint source,
parameters, state, settings and array checksums are validated. The archived
initial seed may be unavailable, since only its verified converged density
is used as a guess, not as a new completed calculation.

A fresh SCF and all requested properties are evaluated at the new geometry.
Quality reports include the source-geometry fingerprint, displacement and
normalized channel density overlaps. Overlap below 0.7 marks continuity
ambiguous; this heuristic is not proof of exact electronic-state identity.
Stretched H2 retains its broken-spin branch along a small bond change.

ORACLE population workflows retain one compatible spin executor so successive
geometries can use this capability. Changing atom order, charge, multiplicity
or calculator settings selects a fresh executor. The ordinary population and
scientific checkpoint caches remain bound to the actual target geometry.

## Sparse AO analytic response and curvature

Sparse stationary references now select sparse AO canonical density-matrix
CPSCF by default in `hessian_operator` and full analytic Hessian assembly.
`response_solver="dense"` explicitly requests the previous canonical audit
route; `response_solver="sparse"` requires a sparse stationary reference.

The sparse route differentiates SP2 projectors at zero temperature and a
recursive rational Fermi matrix function at finite temperature, with separate
fixed-count chemical-potential responses. It reconstructs and certifies the
stationary density before solving the coupled equation. Fock Jacobians,
nuclear directional derivatives, coordinate VJPs and explicit nuclear HVPs
retain their existing MATRIX owners. The common explicit-HVP owner accepts
a pair-packed weighted density without constructing canonical AO orbitals.

AO intermediates use CSR/pair-packed storage; factor solves stream at most
eight dense RHS columns. No full dense AO eigenvector/density/derivative array
or displaced SCF calculation enters this response. Matrix fill, factors and
Krylov storage are budgeted; excess fill or failed fixed-state/CPSCF checks
raises explicitly, without silently switching to dense response. CSR fill
may still become quadratic, and long-range atomic/shell electrostatic or ALPB
kernels can remain dense. This is not a claim of universal linear scaling or
better wall time than dense algebra.

The physical coupled response must have residual below 1e-9. Analytic sparse
HVPs match the dense reference in gas and ALPB water, including fractional
occupations and multicentre D4/charge response. On high-spin
[Fe(H2O)6]2+ (19 atoms), maximum HVP difference was 1.37e-10 Hartree/bohr²
and sparse CPSCF residual 2.58e-13. Both completed SCFs were reused, and
AO densification was forbidden during the sparse HVP.

## Controlled recovery of difficult SCFs

`evaluate(xyz, recover_scf=True)` handles genuine SCF iteration exhaustion.
It tries linear damping, then a warmer seed followed by target-temperature
DIIS. It does not swallow unrelated model or projector certificate failures.
The maximum work is three target-temperature attempts, each bounded by the
configured SCF iteration budget, plus at most 16 warm-seed iterations. The
warm temperature is max(1200 K, four times the requested temperature).

Only a freshly converged result at the original temperature is accepted;
the warm intermediate is never returned as the answer. Attempt records and
the accepted temperature are serialized in quality metadata. Converged and
partial electronic states/checkpoints are retained rather than discarding
completed work. Following/recovery controls enter checkpoint identity.

API, batch, CLI and GUI carry the same options:

```bash
oracle analyze H2.xyz -o H2.xyzin --population-method matrix-spgfn2 \
  --population-follow-instability --population-recover-scf \
  --population-checkpoint-directory ./spin-checkpoints
```

## Chemical qualification and limits

`benchmarks/oracle_spin/chemical_panel.py` declares eight fixed controls:
allyl, benzene radical cation, chloride-water, sodium-diaqua, and singlet/
quintet states of Fe2+ and [Fe(H2O)6]2+. These are declared model-independent
fixed geometries, not xTB-selected geometries or an optimized accuracy set.

`qualify_chemical_panel.py` acquires 16 requested native states (dense and
sparse), eight independent tblite references and four PBE0/def2-SVP references
at 300 K with separately fixed alpha/beta populations. PBE0 uses grid level 2,
one thread and a 1500 MB declared memory allowance. One initial atomic
singlet PBE0 SCF failed its 100-cycle budget; a separately recorded additional
100-cycle damped-DIIS attempt resumed its checkpoint and converged. All other
completed references were reused. Original failure records remain available.

The driver persists per-calculation requests, versions, source/parameter
fingerprints, states and results. It reuses matching completed records and
checkpoints. Implementation parity has explicit 2e-7 Hartree energy and
2e-6 charge/spin/gradient gates; failure produces a nonzero exit. All eight
controls passed. The original internal iron-complex identifier was corrected
to `iron_hexaaqua`; a recorded metadata-only migration retained the completed
calculations. Source/parameter fingerprints were strengthened against the
verified completed checkpoints without repeating SCF.

The higher-level comparison is deliberately separate from implementation
parity. Both methods favor the quintet in these requested iron sectors, but
the energy gaps differ substantially:

| Fixed geometry | MATRIX-spGFN2 quintet minus singlet | PBE0/def2-SVP |
| --- | ---: | ---: |
| Fe2+ | -0.132983 Hartree | approximately -0.078557 Hartree |
| [Fe(H2O)6]2+ | -0.027234 Hartree | -0.080123 Hartree |

These are comparisons of selected converged stationary states, not a
certification of the global ground state or a quantitative accuracy claim for
spin splittings. Generic spin constants are unchanged. PBE0 itself is a
finite-basis comparator, not exact truth. Close or quantitative spin-state
predictions require a separately qualified higher-level protocol.

The final targeted suite passed 147 tests with no failures, errors or skips.
It includes the previous 124 cases, 19 new workflow cases and four additional
shared-owner regressions. Eighteen pre-existing Torch/ALPB deprecation warnings
remain. Compact evidence lives outside Git in
`nano-matrix-oracle-scf-workflows-20261126` beside the repository; electronic
checkpoints and reference restart files are preserved on Oracle. Only source,
tests and documentation enter the commit. Oracle receives a fast-forward
bundle, and no push is performed.

Primary methodological references:

- [Canonical density matrix perturbation theory](https://arxiv.org/abs/1503.07037).
- [PySCF SCF stability analysis and orbital guesses](https://pyscf.org/user/scf).
- [tblite annealing and mixer controls](https://github.com/tblite/tblite/blob/main/man/tblite-run.1.adoc).
- [PySCF fixed-spin Fermi smearing and free-energy output](https://pyscf.org/_modules/pyscf/scf/smearing.html).
