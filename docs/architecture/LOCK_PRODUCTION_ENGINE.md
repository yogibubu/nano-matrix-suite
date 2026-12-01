# LOCK production engine

LOCK exposes a reproducible production layer in `matrix_rovib.api`. It is
independent of individual molecules and applies to rigid, torsional,
multi-coordinate and non-torsional tunnelling models.

## Scientific handoffs

`ScientificArtifact` binds every ORACLE, SMITH, GF, TRINITY and LOCK payload to
its schema, canonical SHA-256 digest and exact predecessor. A production
`LOCKWorkflowRequest` can carry the first four artifacts; LOCK validates them
before diagonalization and writes `lock_artifact_chain.json` with its result.
Changed, reordered or substituted artifacts are rejected.

## Performance

`profile_operator_model` compares dense, Python factorized and compiled
factorized actions with identical vectors. Timings are accepted only after
numerical parity. The compiled C++17 Kronecker kernel accepts a batch of vectors
in one call and releases the Python GIL during the contraction. The `auto`
backend selects it whenever the installed wheel contains the extension.

`AdaptiveSolverPolicy` chooses dense, partial dense, Lanczos or shift invert
from dimension, requested roots and memory budget. `EigenproblemBlock` accepts
`shift_invert_matvec`, the action of `(H - sigma I)^{-1}`, so a matrix-free
preconditioner or sparse factorization can target interior states without
materializing the Hamiltonian.

Parallel block solutions commit warm-start vectors in canonical input order.
`run_checkpointed_blocks` similarly writes content-bound checkpoints after
each returned block and resumes only when the input fingerprint and ordered
block keys agree.

## State identity

`align_eigenstates_by_subspace` combines Hungarian assignment with a unitary
Procrustes alignment inside degenerate manifolds. It removes arbitrary complex
phases and rotations of degenerate eigenvectors before finite differences,
fits or transition-moment comparisons.

## Model hierarchy and uncertainty

`select_model_hierarchy` ranks quartic, sextic, octic and LAM operator sets.
Candidates must be numerically full rank and below the declared parameter
correlation limit. Held-out RMS is used when validation data are supplied;
otherwise BIC selects the smallest adequate hierarchy. The report also records
AICc, rank, correlations and training RMS for every rejected candidate.

Every ordinary assigned-spectrum fit now also runs
`linearized_nested_model_selection`. Parameters are grouped from their public
Hamiltonian paths, so rigid, quartic, sextic, octic, electron-spin, nuclear
and pair interactions enter as physical families without molecule-specific
rules. The diagnostic fixes omitted families at their declared starts,
refits the active directions on a deterministic training subset, and selects
with held-out RMS when enough observations are available. It is explicitly
marked advisory and never replaces the converged nonlinear result.

The uncertainty API provides correlated generalized least squares,
reproducible covariance sampling, nuisance-reoptimized likelihood profiles and
parametric bootstrap refits. These complement the covariance, whitening,
prediction uncertainty and identifiability diagnostics already written by the
native LOCK and MORPHEUS fitters.
The fit artifact separates experimental-only generalized-least-squares
uncertainties from the predicate-augmented covariance. LOCK Studio displays
the automatic hierarchy and experimental uncertainty rank when the result is
loaded.

## General LAM coordinates

`GeneralLAMCoordinate` represents periodic torsions and nonperiodic coordinates
such as inversion, proton transfer or ring motion. `general_lam_surface`
accepts the complete potential, kinetic metric, LAM-rotation coupling,
rotational metric, dipole and spin surfaces produced by ORACLE, SMITH and GF.
No molecular group, coordinate name or molecule-specific Hamiltonian is coded
in LOCK.

## Qualification

`BenchmarkCase` and `run_benchmark_suite` provide a common numerical result for
SPFIT, XIAM, ERHAM, BELGI and experimental comparisons. The repository's LOCK
workflow continues to regenerate the frozen scientific suite, including rigid,
internal-rotor, radical, RAM36 and 17,894-line BELGI gates, on scheduled and
manually requested CI runs.

`profile_lock_real_cases.py` records complete representative paths for CH3SH,
2-methylfuran, CH3O and malonaldehyde and resumes from valid case artifacts.
`validate_lock_production_engine.py` certifies compiled/Python parity,
serial/parallel identity, byte-identical checkpoints, zero-work resume, the
cross-program suite and the four-case profile.

## LOCK Studio

Keymaker opens the existing `rotational_spectroscopy` tool directly as LOCK
Studio. The Studio includes model compilation, rigid and LAM calculations, QM
predicates, fields, rovibronic models, MORPHEUS handoff and a fit-diagnostics
panel. The panel reads native fit JSON and displays numerical rank, RMS,
correlations, fitted uncertainties, active bounds and standardized outliers.
