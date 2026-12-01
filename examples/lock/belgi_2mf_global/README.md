# BELGI-Cs global reference: 2-methylfuran

This directory is the LOCK acceptance reference for a complete one-top
rho-axis calculation. It contains the 21 varied constants and fixed `F` from
Supporting Information Table S1 of Bruckhuisen *et al.*, *Molecules* **27**,
3591 (2022), [DOI 10.3390/molecules27113591](https://doi.org/10.3390/molecules27113591).

`lines.csv.gz` contains all 17,894 rows of Supporting Information Table S3:
14,152 transitions in `vt=0` and 3,742 in `vt=1`, up to `J=70`. Its SHA-256 is
`0ed9ded6ec34f929adcad9a52c5be6e0051121efb9b6597a8be52ed527274421`.
Each row retains the observed frequency, the published observed-minus-BELGI
residual, and the lower-state energy. The BELGI calculated frequency is
therefore `observed_MHz - observed_minus_belgi_MHz`.

Table S1 appears to contain a one-decade exponent error for `delta_J`: the
printed `0.238514e-7 cm-1` is incompatible with both the line list and the
approximately `0.075 kHz` PAS value in the main article. The operational input
uses `0.238514e-8 cm-1` and retains both values plus the numerical evidence in
`belgi_s1.json`. This is an inferred erratum, not an undocumented adjustment.

The extraction is reproducible after unpacking the cited supplementary ZIP:

```bash
python examples/lock/belgi_2mf_global/extract_s3.py \
  "S3 linelist 2MF.pdf"
```

## Acceptance ladder

1. The typed RAM builder must reproduce every Table S1 operator and its sign.
2. With the published constants, LOCK energies must converge with DVR grid and
   torsional contraction size.
3. LOCK must reproduce the published BELGI calculated frequencies over all
   17,894 assignments, including blends and avoided crossings.
4. A 21-parameter refit with `F` fixed must reach or improve the published
   weighted standard deviation of 108.8 kHz.
5. The accepted implementation must retain full-rank diagnostics, serial and
   parallel parity, and a holdout or independent-spectrum prediction.

The small QM-seeded example in `../qm_seeded_refinement` remains useful as a
fast workflow test. It is not the BELGI-equivalence acceptance test.

The executable comparison reconstructs persistent term-value identities from
the published transition network, assigns them globally to LOCK eigenstates,
and uses the printed `Ka,Kc` labels only as a soft tie breaker inside 5 MHz
near-degenerate clusters. The labels remain output metadata; they do not define
state continuity.

The first gate covers all 95 published assignments with `J<=8`:

```bash
python examples/lock/belgi_2mf_global/run.py \
  --j-max 8 \
  --out docs/reports/lock_belgi_2mf_ram_20261015.json
```

It compares LOCK directly with the calculated BELGI frequencies rather than
refitting the data. Passing this gate establishes the RAM operator conventions;
it does not claim full `J<=70` equivalence.

With the Table S1 constants and 21 contracted torsional functions, the
persistent assignment gives 0.025734 MHz RMS for `J<=8`, 0.123097 MHz for all
1,337 lines through `J<=20`, and 0.189465 MHz for all 3,559 lines through
`J<=30`. Increasing the contraction from 21 to 27 and 33 functions changes the
`J<=20` RMS only from 0.123097 to 0.122792 MHz. The remaining smooth high-J
difference is therefore a parameter reproduction issue rather than a
state-label failure or an unconverged torsional contraction.

## Twenty-one-parameter refinement

`refine.py` varies the same 21 constants as Table S1, keeps `F` fixed, uses
persistent state identities, and validates the fitted surface on a wider
`J` range:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python examples/lock/belgi_2mf_global/refine.py \
  --fit-j-max 20 --validation-j-max 30 --max-nfev 3 \
  --out docs/reports/lock_belgi_2mf_refit_20261015.json
```

The deliberately capped three-step qualification is full rank (`21/21`). It
reduces the training LOCK-BELGI RMS from 0.123097 to 0.002291 MHz and predicts
all 3,559 lines through `J<=30` at 0.020643 MHz RMS; 90% of the validation
errors are below 0.006731 MHz. The 2,222 strictly extrapolated lines with
`20<J<=30` have an RMS of 0.026065 MHz. This is below the published BELGI fit standard
deviation of 0.1088 MHz and is consistent with the smooth discrepancy from the
printed constants being dominated by their limited digits. The optimizer status remains
`failed` because the example enforces `max_nfev=3`; the report records
`optimizer_converged=false` and does not count this as a completed global
`J<=70` refit.

## K-dependent contraction and complete fit

`solve_ram_one_top_k_contracted` implements the two-step RAM contraction.  For
each `K` and torsional symmetry it first diagonalizes
`F(p_alpha-rho K)^2 + V(alpha) + k4 p_alpha^4` in the 21-function Fourier
basis `exp(i(3k+sigma)alpha)`, retains nine torsional functions, and then
diagonalizes the complete 21-parameter rotation-torsion Hamiltonian.  The A
and E blocks are independent.  The second step can retain only the three
lowest torsional manifolds needed by the `vt=0,1` data.

The direct full-data comparison is:

```bash
python examples/lock/belgi_2mf_global/run.py \
  --contraction ram-k --j-max 70 --workers 4 --tracking-steps 8 \
  --out docs/reports/lock_belgi_2mf_ram_k_j70.json
```

`--tracking-steps` follows each contracted eigenstate from the uncoupled
torsion/rotation limit by maximum overlap.  The transition-network assignment
then follows complete `(symmetry, vt, Ka, J-Ka-Kc)` ladders across adjacent
`J` blocks.  This combination remains stable at avoided crossings where an
independent energy ordering can exchange two high-J states.

`refine_k.py` fits all 17,894 observations through `J=70`.  It keeps `F`
fixed, varies the other 21 Table S1 constants, evaluates their
Hellmann-Feynman derivatives in the K-dependent contracted basis, and updates
that basis after every accepted iteration.  The default hybrid Jacobian also
rebuilds the contraction at central displacements of `V3`, `V6`, `rho`, and
`k4`; `--jacobian hellmann-feynman` provides a faster exploratory mode.
Persistent identities are first
bound from the term-value network and then refined against the complete BELGI
transition network.  This last step resolves high-J state exchanges that
cannot be determined from the four-decimal lower-state energies alone.

```bash
python examples/lock/belgi_2mf_global/refine_k.py \
  --target belgi --jacobian hybrid --max-iterations 2 --workers 4 \
  --out docs/reports/lock_belgi_2mf_ram_k_global_fit_final_20261015.json.gz

python examples/lock/belgi_2mf_global/refine_k.py \
  --start-report docs/reports/lock_belgi_2mf_ram_k_global_fit_final_20261015.json.gz \
  --target observed --jacobian hybrid --max-iterations 1 --workers 4 \
  --out docs/reports/lock_belgi_2mf_ram_k_global_fit_observed_20261015.json.gz
```

The complete calculation is Hermitian and full rank (`21/21`).  Global ladder
tracking removes the two former multi-MHz assignment outliers: all 17,894
lines are retained and none has an absolute residual above 1 MHz.  The final
hybrid calculation gives 0.003455 MHz LOCK-minus-BELGI RMS and 0.108852 MHz
calculated-minus-observed RMS.  Reconstructing the printed BELGI residuals
gives 0.108823 MHz; the paper's 0.1088 MHz figure is therefore a rounded
summary rather than a literal 0.108800 MHz numerical gate.

The outlier diagnosis is independently reproducible:

```bash
python examples/lock/belgi_2mf_global/diagnose_high_j.py \
  --fit-report docs/reports/lock_belgi_2mf_ram_k_global_fit_observed_20261015.json.gz \
  --out docs/reports/lock_belgi_2mf_high_j_diagnostic_20261015.json
```

It varies the Fourier half-width and the number of K-dependent torsional
functions, compares explicit E+ and E- sectors, and records both the former
rank-25 assignment and the continuous rank-24 ladder.  The corrected
frequencies change by less than `4e-7 MHz` across the tested contractions and
the E partners agree within `2e-7 MHz`.

The RAM assembler and factorized Hellmann-Feynman contractions use the
automatically built C++ extension when it is available.  Independent `J`
blocks run concurrently:

```bash
python examples/lock/belgi_2mf_global/benchmark_ram_k.py \
  --parallel-workers 4 \
  --out docs/reports/lock_ram_k_performance_20261015.json
```

On the reference Apple Silicon run, the complete `J=0..70` energy and
21-parameter derivative workload takes 54.90 s with one worker and 37.69 s
with four workers (1.46x).  Serial and parallel energies and derivatives are
compared before the benchmark returns success.

## Avoided-crossing and operator-parity audit

The complete `J<=70` assignment now performs two complementary global steps:
dynamic programming follows each asymmetric-top ladder, and a general paired
ladder pass tests coordinated tail exchanges at avoided crossings.  The second
step uses all incident transitions and has no molecule-specific state or line
list.  Reproduce the assignment-only audit with:

```bash
python examples/lock/belgi_2mf_global/audit_assignment_crossings.py \
  --fit-report docs/reports/lock_belgi_2mf_ram_k_global_fit_observed_20261015.json.gz \
  --out docs/reports/lock_belgi_2mf_assignment_audit_20261016.json \
  --workers 4 --check
```

It removes four exchanged high-J E-doublet assignments, reducing the
LOCK-minus-BELGI RMS from 3.455 to 2.495 kHz and the maximum absolute difference
from 207.470 to 22.997 kHz. An unregularized continuation of the same
21-parameter model, using one refreshed analytic Jacobian followed by two
reused-Jacobian steps, reaches 0.468 kHz over all 17,894 lines at rank 21/21.
The corresponding observed-line RMS is 108.824 kHz, compared with 108.823 kHz
for the published BELGI calculation. Table S3 prints both the observed
frequencies and observed-minus-calculated residuals to 1 kHz, so 0.5 kHz is the
reproducible equivalence threshold for the reconstructed BELGI frequencies.

The accepted artifact and restart state are
`docs/reports/lock_belgi_2mf_unregularized_convergence_20261016.json.gz` and
`docs/reports/lock_belgi_2mf_unregularized_convergence_20261016.checkpoint.json`.
