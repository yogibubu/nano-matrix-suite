# Same-checkpoint molecular GDV/l718 qualification

The four original inputs were explicitly approved on 1 November 2026.
`approval.json` binds that authorization to the proposal hash. Both TD jobs
completed. The initial TI was interrupted after a budget-unit audit:
GDV reads `MaxInt` in millions (`ClDat(2) = GFloat(ITIIMx)*TenP6`), so the
original literal 1000000 did not implement the intended million-integral
budget. Its records remain archived and are not completed benchmark results.

The user separately approved the exact correction `MaxInt=1` in both TI inputs.
`corrected-ti/` retains those inputs, proposal and hash-bound authorization.
The corrected executions use a separate output directory. Source checkpoint
files are preserved. `run.py` records their hashes before launching, verifies
Oracle, uses one thread and 128 GB, and refuses to overwrite unfinished jobs.

`compare.py` reads the same unmodified formatted checkpoints and builds the
Cartesian AH model with existing Gaussian mode conversion and mass-weighted
Eckart alignment. It keeps GDV's final-state HT expansion reference, rather
than substituting the ESALC model used in other comparisons. Both raw finite-
temperature and separately printed zero-temperature TD columns can be checked.
No energy/area/peak adjustment is made in the raw spectral comparison.

Current molecular results are qualification work, not a completed speed claim.
Source inspection identified a separate FFT-index axis convention in this GDV
build; any index-derived diagnostic must retain and report the original axes
and original residuals alongside it. No modified GDV executable is distributed.
