# Target-directed refinement in the general TRINITY polyad solver

## Public route

The implementation is `matrix_trinity.targeted_polyads`, shared by:

- `solve_sonic_gvpt2(..., targeted_polyad_options=...)`;
- `solve_sonic_gvpt2_adaptive(..., targeted_polyad_options=...)`;
- both Hessian/Cartesian acquisition wrappers;
- `run_esalci_gvpt2_protocol`, including its ESALC/Keymaker wrappers.

For an existing saved `SonicGVPT2Result`, call
`refine_sonic_gvpt2_polyads(field, reference, target_states=...)` directly.
This reuses the reference states and polyads instead of repeating acquisition
or the initial GVPT2 calculation. Molecular mode assignments and experimental
values never enter the refinement engine.

The additional profile is explicitly selected; existing requests retain their
previous resonance policy. A production solver raises
`TargetedPolyadConvergenceError` when its requested refinement cannot converge.
The exception carries the last accepted diagnostic state in `.result`.
`require_convergence=False` is confined to the direct diagnostic adapter;
the production solver entry points reject this override.

```python
from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2_adaptive

targets = tuple(sorted(set(map(tuple, transition_endpoints))))
result = solve_sonic_gvpt2_adaptive(
    field,
    seed_states=targets,
    energy_tolerance_cm=0.01,
    max_total_quanta=4,
    max_mode_quanta=4,
    max_states=512,
    resonance_policy="gdv",
    targeted_polyad_options={
        "energy_tolerance_cm": 0.01,
        "wavefunction_tolerance": 0.01,
        "external_amplitude_tolerance": 0.1,
        "maximum_iterations": 12,
        "batch_size": 1,
        "checkpoint_path": "polyad-refinement.json",
    },
)
```

The same options can be passed to `run_esalci_gvpt2_protocol`. Property
contractions then receive the refined energies, eigenvectors, assignments,
and matching internal-resolvent exclusions through the ordinary
`SonicGVPT2Result` interface. A preceding IR convergence criterion concerns
the initial reference; the extra profile records its own energy/vector
criteria separately and does not relabel them as an IR-intensity error bound.

## Target-dependent selection

For requested columns C in a selected component P, the external estimate is

    a(q,r) = sum over a in P of K(q,a) C(a,r) / [E(r)-D(q)].

D and K are the deperturbed diagonal and retained off-diagonal elements of
one occupation-indexed GVPT2 effective operator. The candidate generator
covers both accepted Fermi exchanges and Darling–Dennison 1–1, 2–2 and 1–3
exchanges inside the declared energy window. Available DD elements above
the declared numerical zero are completed even when initial graph screening
omitted them. This completion policy is recorded separately from the initial
resonance decisions.

Contributions are summed as complex amplitudes before taking each external
row norm across requested eigenstates. Selection therefore preserves coherent
cancellations and is phase invariant. The row norm is also invariant under
unitary rotations of degenerate target columns with a common denominator.
A near-zero external denominator forces promotion rather than discarding
that contribution. Nonresonant cubic channels remain in the perturbative
normal form and its property dressing.

Selection is balanced across requested components: `batch_size` is the
maximum number of additions per component and expansion. Components merge
when their selected states overlap. Reaching any member of an existing
reference polyad completes that entire original polyad before merging.

## Matrix and property consistency

For each accepted component the adapter restricts the same fixed operator,

    H(P) = P H_GVPT2 P.

The native fixed solver, adaptive solver and refinement adapter share
`GVPT2EffectiveOperator`: quartic expectations, virtual cubic contractions,
Fermi classification and GDV DD coefficient conventions. Its diagonal and
pair elements depend on occupation labels and the declared operator profile,
never on membership in P. In particular, adding a product cannot remove a
virtual contribution or add a bare coupling for a channel still treated
perturbatively. Support invariance is checked directly in qualification.

The operator profile is saved in new native results. Historical references
must provide explicit `operator_options`; the adapter does not infer a
resonance policy from molecular labels or experimental lines. The constant
pseudopotential and common ground-state origin are preserved. Harmonic
energies, occupation-change screening and contractions are cached.

A semidiagonal source requires `allow_reduced_quartic_model=True`, explicitly
treating the supplied tensor polynomial as the reduced model. Closure then
concerns that declared operator and coverage. The earlier
`CubicDressedWorkspace` remains a diagnostic alternative: its bare
H0+V3+V4 plus external self-energy changes the perturbative partition when P
changes and is not the production GVPT2 refinement profile.

Tracking uses a fixed first-order nonresonant contact frame, its full Gram
metric and individual function normalization. The frame columns are
independent of the selected support; orthogonalizing the selected columns
would instead change the old physical functions on each expansion. This
tracking metric does not replace second-order property contractions.
Spectator families are balanced by translating whole source/partner paths
between compatible requested endpoints, retaining only nonzero operator
matrix elements. No molecular parameter or experimental residual enters this
translation.

The result retains unrelated reference levels and blocks. Refined blocks
share their root assignments, energies and eigenvectors with the property
solver. Internal-resolvent exclusions contain the actually retained nonzero pairs;
probabilities are not generated by replacing frequencies alone. The public
resonance ledger records the couplings actually retained in closed blocks,
with the preceding selection decisions preserved as diagnostics.

## Stopping and restart

Convergence requires both the external score criterion and stability after
an actual expansion. Wavefunction stability compares normalized functions
in their common contact frame, not just the vectors projected onto P.
A component with no remaining nonzero external edges is closed for the
declared operator; it can terminate exactly without demanding that its final
finite expansion have a small increment. Roots are followed by one-to-one overlap assignment.

By default the energy check covers individual target levels. The general
engine also accepts finite `energy_combinations`: each row is a linear
observable of the supplied target energies. For a hot-band spacing its
coefficients are +1, -1, -1, +1 on the upper, spectator, carrier and ground
levels. Raw individual level increments remain in the diagnostic history.

Quantum limits, excluded modes, total selected states, and iterations are explicit resource/domain guards. Omitted significant
contributions across a boundary cause a failure; they are not removed before
checking convergence. An unchanged support cannot manufacture a zero-change
convergence result.

Atomic checkpoints contain accepted support, pending expansion, tracked
columns, history and physical/implementation fingerprints. Interrupted runs
resume those objects. Increasing state, quantum or iteration budgets can
continue an otherwise identical checkpoint. Changes to physical input,
implementation, tolerances or observables require a new checkpoint.
`warm_start_checkpoint` can reuse previously acquired occupations after an
operator change; it discards old eigenvectors and convergence history and
reassembles the new operator on those occupations. A resumed
re-evaluation of unchanged support cannot certify convergence.

## Qualification

`benchmarks/gvpt2_rates/qualify_targeted_polyads.py` exercises an independent
complex six-state Hamiltonian, phase covariance, coherent cancellation,
interruption/resume, wrong-identity rejection, domain guards, both public
solver entry points, constant pseudopotential, quartic-coverage consent and
production rejection of a partial spectrum, fixed matrix support invariance,
contact-frame support invariance and decoupled-spectator consistency.

`benchmarks/gvpt2_rates/qualify_targeted_hotbands.py` calls the production
adapter on an arbitrary saved field and assignment file. The nine naphthalene
sequences use the same B3LYP/6-31G(d) ESALC-C field throughout. The fixed
operator continuation converges with 159 products: last spacing increment
0.005854 cm^-1 and normalized function increment 0.009016, below the declared
0.01 tolerances. Its experimental spacing RMS is 1.064950 cm^-1 versus
0.714678 cm^-1 for the original screened GDV graph. Numerical convergence
of the completed operator therefore does not establish improved experimental
accuracy. All nine sequences remain in the comparison; experimental values
never enter the selection. The earlier moving-partition partial runs are
separate diagnostics. Molecular transition rates were not requalified by
this energy/function convergence test.
