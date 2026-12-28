# Translation-sector Fourier--sine assembly

The resident `_axes`, `_products`, `_validate_translation_fields`,
`_cut_product_projection`, `diagonalize_hermitian` and `LAMBasis` owners were
inspected and reused. No quadrature, eigensolver or pruning algorithm is
introduced. Once translation invariance is checked, the weak Hamiltonian is
assembled directly in each cyclic sector. Only the selected sector columns
are built; the zero inter-sector Hamiltonian blocks and the full tensor
Hamiltonian are never allocated. Identity projections are skipped. Returned
weighted wavefunctions and their first/second momentum actions use the same
ordering, boundary-degeneracy completion, physical fields and contraction.

The same archived methyl/skeletal surface is solved with the pre-change
commit dcd30295d and this implementation, sequentially on oracle.sns.it with
16 requested BLAS threads and 128 GiB virtual-memory limit. Both calculations
retain 192 internal states per sector and evaluate the same rotational
transitions through J=4. No electronic point is added. The separate runtime
staging path preserves the pre-change checkout and all prior checkpoints.

One paired execution gives:

| Quantity | Full product assembly | Sector assembly |
| --- | ---: | ---: |
| Internal solve (s) | 15.3503 | 12.5888 |
| Rotation and contraction (s) | 5.6108 | 6.0324 |
| Peak resident memory (GiB) | 6.5780 | 2.4950 |

Peak memory includes the entire replay process; it is not a matrix-size
estimate. The maximum line-frequency change is 0.0261 Hz and the ground A/E
gap changes by 0.0475 Hz. The memory reduction is 62.07%; the internal solve
is 1.219 times faster. The timings describe this paired execution.

`baseline.json`, `optimized.json` and the time reports are saved remote
outputs. `summarize.py` only summarizes these saved records. `replay_general.py`
reproduces either calculation using the original reference archive already
preserved in the LOCK manuscript evidence. Quadratic and quartic mixed-metric
regressions compare with an independently assembled full weak form. A
three-coordinate test checks two cyclic axes with 15 combined sectors.
