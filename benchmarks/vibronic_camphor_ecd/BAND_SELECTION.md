# Band-directed E1/M1 TI selection

This benchmark reuses the completed camphor harmonic fields, E1/M1 derivatives,
zero-temperature TD reference and exact C++ Hermite recurrence. No electronic
points or nuclear Hamiltonians are changed.

## General implementation

`harmonic_operator_spectrum` accepts two optional adaptive-TI controls, also
forwarded by the existing ECD/CPL wrappers:

- `selection_energy_bias_per_cm`: multiply the *ranking proposal* by
  `exp(-bias * (E_final - E_initial))`. Positive bias favors low excitation
  energy; negative bias is accepted only if the Gaussian remains normalizable.
  The common electronic origin is an irrelevant constant in this ranking.
- `selection_channel_weights`: strictly positive finite weights, one per input
  amplitude channel, for the `operator_c2` proposal. This permits balancing
  channels with different strength scales. These weights apply only to ranking.

The existing conditional C2 tree, native traversal, native recurrence, physical
quadratic forms, thermal populations and positive-norm omission bounds are
reused. Neither control rescales the returned physical strengths. The signed
ECD interference is never clipped. Checkpoint identity includes the new
controls; changing them cannot silently resume a different ordering. Defaults
retain the previous traversal bit for bit.

## Fixed protocol

1. Choose a band and a TD profile before selecting additional TI lines. Reuse
   identical electronic/nuclear inputs, temperature and line width.
2. For the low band 30000–33000 cm^-1, fix bias to 3/bandwidth = 0.001 cm.
   Hold that value fixed as the transition budget increases. This is an
   exponential preference, not a hard energy cutoff or a discarded branch.
3. Compare 500000, 2000000 and 4000000 transitions, resuming each checkpoint.
   Preserve the unbiased five-million-line result as an independent reference.
4. Integrate each physical Gaussian line analytically over each band, including
   tails from lines outside the band. Compare to TD integrated at the exact
   same edges. Use sigma = 100 cm^-1, 0 K, without profile renormalization.
5. Compare exact Gaussian sums on a 50 cm^-1 grid in the low band, including
   signed ECD, against the same TD profile. Record both relative peak and L1
   errors. An integrated signed area by itself is insufficient.
6. Report global captured norm separately. A band-area ratio versus TD is an
   empirical comparison, not a new rigorous omission certificate and not
   convergence of the whole 75-mode spectrum.

The optional E1/M1-balanced pilot uses inverse integrated E1/M1 TD strengths
as its channel weights. It is evaluated separately, without changing the
unweighted physical bank norm or choosing weights from the measured spectrum.

## Qualification and reproduction

`qualify_band_selection.py` checks unchanged defaults, unchanged physical
strengths on a complete coupled two-mode finite domain, agreement between
Python and C++ paths at 0 and 298.15 K, checkpoint restart, and rejection of an
unsafe exponential tilt or a changed checkpoint identity.

All substantial work runs on the verified host `oracle.sns.it`, with one BLAS
and OpenMP thread. The isolated module override, checkpoints and full line lists
are preserved under:

`/local/scratch/home/enzo/matrix_jobs/vibronic_camphor_ecd_20261101/band-selection-20261102/`

`refine_band_ti.py` performs each finite run; `compare_band_selection.py` compares
cached lines and includes the previous five-million-line checkpoint output.
Compact result/qualification files are archived in `band-selection-evidence/`.
Run timings include checkpoint restore/write and result materialization, but
exclude subsequent compression of the optional line archive. A resumed-run
wall time is an incremental cost, not the cost from an empty cache.

## Recorded result

The fixed low-band bias improves recovered band intensity without changing any
line strength. Areas below include Gaussian tails across the band boundaries.

| Ranking | Transitions | E1 area / TD | ECD area / TD | ECD profile relative L1 error |
|---|---:|---:|---:|---:|
| Unbiased operator C2 | 500,000 | 82.41% | 83.66% | 16.35% |
| Band-directed operator C2 | 500,000 | 94.59% | 95.08% | 4.93% |
| Band-directed operator C2 | 2,000,000 | 98.39% | 98.61% | 1.40% |
| Band-directed operator C2 | 4,000,000 | 99.19% | 99.31% | 0.69% |
| Previous unbiased operator C2 | 5,000,000 | 95.10% | 95.69% | 4.31% |

At four million lines, the low-band E1/M1/ECD maximum profile errors relative
to each TD peak are 2.20%, 1.97%, and 1.73%, respectively. Their integrated
relative absolute profile errors are 0.81%, 0.80%, and 0.69%. The global norm
retains only 24.43% of the full positive bank norm: these results qualify the
specified band only.

The matched 500,000-line runs take 9.72 s without the energy bias and 8.55 s
with it. The checkpoint continuations to two and four million lines take
14.40 s and 29.11 s, respectively; the cumulative recorded numerical time is
52.06 s. These are one-thread Oracle timings under the archive convention
above, not an end-to-end time including compressed-line export.

E1/M1 channel balancing does not improve this low-band control: at 500,000
lines, applying it to the biased proposal gives 93.93% E1 recovery versus
94.59% without it. It remains an explicit optional ranking control and is not
enabled for the qualified low-band sequence. No higher-band convergence is
inferred from this result.
