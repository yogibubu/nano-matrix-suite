# LOCK RAM overlap tracking qualification

## Implementation

`solve_ram_one_top_k_contracted` can now return primitive-basis state vectors
on request. `track_ram_states_by_overlap` performs a global Hungarian
assignment independently in the A and E+ sectors and reports every assigned
squared overlap together with its minimum and mean. During fitting, vectors are
stored only for levels separated by less than a configurable energy window,
and the reference is committed only after an accepted optimizer step.

Per-J level-count maps remain available independently of overlap tracking. A
focused regression verifies that adaptive and constant retention give the same
common spectrum and that an unchanged Hamiltonian maps every state with unit
overlap.

## CH3SH

The production diagnostic covers 967 transitions in the difficult
`J=37-39` window. The mean squared overlap between the printed-parameter and
refined-parameter solutions is 0.976262 within the selected clusters. Fifty state indices differ between
term-value and overlap assignments, but the frequency RMS changes only from
0.314402 to 0.314356 MHz. The maximum residual is unchanged. State identity is
therefore not the source of the remaining complete-data differential, and no
additional fit was started.

## 2-methylfuran

The independent BELGI case covers the `J=68-70` blocks between two fitted
parameter artifacts. The mean squared overlap is 0.980984 within the selected clusters and the local
high-J differential decreases from 0.545250 to 0.478084 MHz. This confirms
that overlap tracking transfers across molecules. It also confirms that local
overlap is insufficient at coordinated avoided crossings: the established
global transition-network ladder optimization is still required for the final
0.000468 MHz all-line LOCK--BELGI equivalence.

## Continuous integration

Linux and macOS run reduced CH3SH (`J=7-9`) and 2-methylfuran (`J=18-20`)
overlap checks. The workflow uploads both JSON reports. Unit regressions cover
adaptive-retention parity, exact identity mapping, invalid level maps, and fit
restart with reuse of saved predictions and the saved scaled Jacobian.

For the production CH3SH window, selective storage retains 1,974 vectors
instead of 4,620. The stored arrays occupy 99.8 MB instead of an estimated
233.5 MB, a 57.3% reduction. The measured selective-vector solve overhead is
0.1% relative to the energy-only reference solve.

## Evidence

- `docs/reports/lock_ch3sh_overlap_tracking_20261016.json`
- `docs/reports/lock_2mf_overlap_tracking_20261016.json`
- `docs/reports/lock_ram_overlap_refinement_decision_20261016.json`
- `tests/test_matrix_lock.py`
- `.github/workflows/lock.yml`

The LOCK manuscript and Supporting Information compile successfully with these
results included.
