# General targeted TI selection

The shared TI engines accept `selection="targeted"` and one or more disjoint
`selection_windows_cm=[[lower, upper], ...]` intervals. No molecular labels or
ECD-specific constants occur in the implementation.

## Operator bank and optical wrappers

```python
result = harmonic_circular_spectrum(
    model, electric, magnetic,
    electric_gradient=de, magnetic_gradient=dm,
    method="TI", selection="targeted",
    selection_windows_cm=[[30000., 33000.]], target_fraction=.99,
    gaussian_sigma_cm=100., time_step_fs=.25, time_points=4097,
    selection_profile_peak_tolerance=.02, selection_profile_L1_tolerance=.01,
    selection_assignment_report_path="assignments.json",
    maximum_states=4_000_000, maximum_transitions=4_000_000,
    maximum_integrals=16_000_000,
    backend="cpp", native_executable=executable,
    checkpoint_path=checkpoint, resume=True,
)
```

The same controls apply to `harmonic_operator_spectrum` for arbitrary Hermitian
forms and to existing optical wrappers (ECD/CPL, TPA/TPCD and MCD). The existing
serialized optical workflow discovers these controls from the shared signature.

## Standard FC/HT TI and ESALC workflow

```python
result = harmonic_vibronic_ti(
    model, operator="FCHT", kind="emission", temperature_K=298.15,
    selection="targeted", selection_windows_cm=[[lower, upper]],
    target_fraction=.99, line_format="columns",
    selection_reference_controls={
        "time_step_fs": .25, "time_points": 4097,
        "gaussian_sigma_cm": 100.,
    },
    backend="cpp", native_executable=executable,
)
```

These fields are also accepted in the `ti` section of the ESALC vibronic
workflow. Absorption and emission windows always use the returned physical
photon-wavenumber convention.

## Algorithm and stopping

1. Calculate the same-model analytic TD reference with the same temperature,
   operator and line width. For arbitrary forms, append the identity form to
   obtain a positive bank-norm density independent of signed cancellations.
2. Choose the exponential ranking bias from the TD bank mean/variance and the
   requested-window mean, bounded by three inverse window widths. Reduce it
   deterministically until the tilted Gaussian is normalizable. An explicit
   `selection_energy_bias_per_cm` overrides that choice, including zero.
3. Reuse the existing operator-aware C2 tree and exact physical C++ recurrence.
   The ranking bias and optional channel weights never rescale line strengths.
4. Accumulate each selected line's broadened contribution to **every** requested
   window, including tails from lines outside the window. Stop only when every
   positive-bank area reaches `target_fraction` AND all observable profiles
   meet the relative peak and L1 tolerances (defaults 2% and 1%). Tolerances
   can be scalar or broadcast over windows/observables. A separate absolute
   tolerance and an explicitly reported roundoff floor cover zero channels.
5. Incrementally accumulate signed observable areas and exact broadened TI profiles at
   `selection_profile_points` nodes per window (65 by default). TD comparison
   values and areas use the periodic Fourier polynomial of its FFT grid, not
   linear interpolation of narrow bands.

Gaussian and Lorentz line shapes are supported separately; a mixed Voigt shape
is rejected explicitly. The reference time step/aliasing must be qualified for
the model. Window recovery is a numerical TD-reference comparison, not a
rigorous global omission certificate. `diagnostics.convergence_scope`,
`diagnostics.targeted_selection`, `diagnostics.global_norm_converged` and the
unchanged global `captured_fraction` make the distinction explicit. Exhausted
budgets remain unconverged for the requested goal. No spectrum is normalized.

Checkpoints retain physical states, strengths and recurrence workspaces. A new
window goal recomputes its accumulators from the stored lines; it can reuse the
checkpoint if the actual ranking/domain/model are unchanged. The bias remains
part of the identity, so an automatic change of ordering is rejected on resume.

## Multiple windows and assignment export

With multiple windows, `selection_window_rankings=True` builds one tilted C2
ranking per window. Unfinished windows receive round-robin service; finished
ones pause. Packed, collision-checked occupation keys remove duplicate lines
before the physical recurrence. Every ranking shares the SAME integral cache.
`selection_window_rankings=False` retains a single combined ranking, including
for reuse of an existing single-tree checkpoint. Explicit biases may be scalar
or one per window. Checkpoints preserve all child heaps, selected keys, pending
lines and the shared cache; changing convergence tolerances recomputes the
window/profile accumulators from stored physical lines.

The returned `assignment_report` summarizes every selected line, separating
centers inside the window from external tails. Its displayed tables contain
up to `selection_assignment_limit` transitions per observable and bank norm
(default 50), with initial/final occupations, readable one-based mode labels,
frequency, physical signed strength, FC/HT/interference decomposition, and
broadened window contribution. The complete state-to-state columns remain in
the result/checkpoint. `selection_assignment_report_path` writes a portable
JSON report including TD curves, criteria and all-line totals. Displayed-table
truncation never changes the spectrum or the window totals.

## Qualification

All numerical work was run on verified `oracle.sns.it`, with one BLAS/OpenMP
thread. `qualify.py` covers FC, HT and FC+HT at 0/298.15 K in absorption/emission,
multiple windows, ECD on Python and C++, CPL, signed-only forms, Lorentz width,
restart prefixes, changed windows with preserved ranking, and invalid inputs.
`evidence/regression.json` verifies unchanged default output bit for bit and
unchanged physical strengths when ranking changes.

`qualify_extensions.py` additionally verifies profile-only refusal despite
area recovery above 99%, finite-domain refusal, successful basis enlargement,
distinct per-window biases, deduplication across multiple packed words,
shared-cache native FC/HT, optical report labels, exact component sums,
inside/tail totals, empty-budget reports and forest checkpoint restart.
The two-window fixture uses 1,396 unique transitions and removes 40 duplicate
candidates. All 17 checks and the unchanged-default regression pass.

`continue_camphor.py` resumes the four-million-line checkpoint with the same
0.001 cm ranking bias. Area and profile stopping require 4,417,792 transitions:
417,792 additional physical evaluations. Window recovery is 99.2758%, with
E1/M1/ECD relative peak errors 2.0000%/1.7860%/1.5607% and relative L1 errors
0.7260%/0.7114%/0.6186%. Global bank recovery is 25.0392%. The continuation,
including restoration, profile checks, assignment construction and checkpoint
writing, takes 19.83 s on one Oracle thread. This is an incremental timing.
A separate zero-new-transition replay verifies report export; the original
continuation result is retained separately in `extensions-evidence/`.

Oracle workspaces and checkpoints are preserved at
`/local/scratch/home/enzo/matrix_jobs/targeted_ti_extensions_20261102/`.

## Assignment stability and window edges

`qualify_camphor_assignments.py` performs three requested closeout controls
without changing the molecular model, physical property expansion, line width,
temperature or ranking bias:

1. Resume the accepted checkpoint with 129 profile points, a 99.5% bank target,
   and tighter 1% peak/0.5% L1 error goals for every operator.
2. Extend the window by 250 cm^-1 at both ends, retaining the 99.5% bank target
   and the original 2% peak/1% L1 profile goals in that wider interval; replay
   the original interval afterward against its tighter goals.
3. Export signed profiles and the strongest state-to-state assignments for the
   publication figure, comparing full occupation vectors and FC/HT/interference
   strengths of the leading 20 positive-bank and ECD contributions.

The original checkpoint is copied, not overwritten. Completed cases and profile
arrays are reused on continuation. Failed finite-budget attempts are retained
with their transition counts before a case is continued. The final cap is
12 million unique transitions and 32 million cached integrals. The original
8-million-transition controls are archived separately, including the electric
peak error of 1.0918% that correctly prevents tighter convergence. All times
are incremental and include restoration and checkpoint/report work. No new
electronic points are requested or launched.

All final controls pass (`assignment-stability-evidence/summary.json`). The
central tighter calculation stops at 8,689,408 transitions (99.6551% bank
recovery; ECD peak/L1 errors 0.7673%/0.2928%). The wider window stops at
11,393,024 transitions (99.5000% recovery; ECD peak/L1 1.1334%/0.4131% under
the stated wider-window goals). Replaying that list in the original interval
gives 99.7470% recovery, with ECD peak/L1 errors 0.5700%/0.2149%. Both sets
of 20 leading assignments keep the same order and have zero observed change
in transition energies and FC/HT/interference strengths. The compact archive
includes the initial finite-budget attempts; large checkpoints stay on Oracle.
