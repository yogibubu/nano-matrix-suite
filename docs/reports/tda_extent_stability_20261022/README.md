# Fixed-default extent diagnostics and convergence

All quantum calculations ran on Oracle in the isolated `tda-extent-stability-20261022-v1` directory. Production parameters are unchanged: PBE0 ground state, response exchange 0.225, beta 0.5 (and beta 0 controls), original Ohno Coulomb interaction. No response ERIs, fit, geometry optimization or nuclear derivatives were introduced.

## Model contracts

The native GFN2/TDA-xTB implementation provides its own analytic gradients and Hessian actions. Imported canonical restricted HF/DFT references supply Fock, energies, coefficients, occupations, overlap, dipoles and r². Their semiempirical response is currently a vertical-spectrum model. Imported energies must not be combined with the native derivative Hamiltonian. The manuscript includes a side-by-side contract table.

## Uracil: why the default raises this state

On the full AVTZ reference the tracked state changes from root 6 to root 8, with amplitude overlap 0.986775 and two-sided margin 0.859833. Its hole has odd reflection parity and its particle even reflection parity; the dominant NTO weight is 0.98699 before and 0.98902 after filtering. Thus this is a stable pi-to-diffuse excitation correspondence, not a match chosen by energy.

| Expectation / eV | beta 0 | beta 0.5 |
| --- | ---: | ---: |
| Orbital gaps | 7.812122 | 7.821207 |
| Coulomb 2J | <1e-20 | <1e-20 |
| Exchange -aX K | -1.536085 | -1.173635 |
| Excitation energy | 6.276037 | 6.647572 |
| Error against frozen 6.052 eV TBE | +0.224037 | +0.595572 |

The near-zero Coulomb term follows from the planar odd/even orbital transition populations of this state. Evaluating the filtered operator on the unchanged original eigenvector raises its expectation by 0.391359 eV; rediagonalization reduces this by 0.019824 eV. The final change is +0.371535 eV. Particle rms radius about its own centroid changes from 7.9894 to 7.6241 bohr; hole radius changes from 3.6599 to 3.6866 bohr. Particle density weight above the diagnostic centered-extent threshold 3q0 changes from 0.4240 to 0.3483. This threshold is a descriptive projector, not a new response parameter or a universal valence/Rydberg partition.

## Virtual convergence

Anchor targets are the assigned AVTZ/default states and are propagated across bases by cross-AO transition-density overlaps. Within each basis, each truncated state is compared to its matched full-space state. Acceptance requires overlap >=0.7, two-sided margin >=0.1 and absolute energy change <=0.05 eV. No closest-TBE assignment is used.

| System / basis | Full virtuals | 20 eV max shift / eV | 40 eV | 80 eV |
| --- | ---: | ---: | ---: | ---: |
| Pyridine / AVDZ | 174 | 0.005502 | 0.003579 | 0.000488 |
| Pyridine / AVTZ | 434 | 0.003505 | 0.001856 | 0.000920 |
| Pyrrole / AVDZ | 152 | 0.068723 | 0.021884 | 0.003278 |
| Pyrrole / AVTZ | 382 | 0.020092 | 0.012251 | 0.004680 |
| Uracil / AVDZ | 207 | 0.002466 | 0.000102 | 0.000004 |
| Uracil / AVTZ | 511 | 0.003890 | 0.000405 | 0.000125 |
| Uracil / AVDZ + ET | 303 | 0.002574 | 0.000304 | 0.000188 |

All tracked Rydberg cases satisfy the frozen energy/overlap criterion at 40 eV; the maximum is 0.021884 eV, and 80 eV reduces it to 0.004680 eV. This is a recommendation for this inspected sample, not a global changed virtual default or an oscillator-strength convergence claim. The filter is constructed in the retained space, so filtering and truncation need not commute; random-probe operator differences are archived in each result. Convergence is assessed on the actual recalculated truncated model.

## Basis sensitivity remains

For default-model matched Rydbergs the largest AVDZ/AVTZ shifts are 0.043202 eV (pyridine), 0.051844 eV (pyrrole), and 0.001631 eV (uracil), with minimum cross-basis overlaps 0.992609, 0.936699 and 0.994553, respectively.

The extra uracil control adds one uncontracted diffuse shell per element/angular momentum to aug-cc-pVDZ with exponent alpha_min²/alpha_next. It is explicitly **not** the standard d-aug-cc-pVDZ basis. The exact shells are in `uracil_extra/basis.json`. The minimum AO-overlap eigenvalue is 5.06e-9; PySCF removes seven linearly dependent AO directions, retaining 332 MOs (29 occupied and 303 virtual). This is a diffuse-space stress control, not a basis-limit extrapolation.

For the continuation of the original uracil target, the default energy changes from 6.649203 eV (AVDZ) to 6.536013 eV (extra diffuse), a reduction of 0.113189 eV with cross-basis overlap 0.899557. The corresponding undamped energy changes from 6.307505 to 6.003953 eV (overlap 0.808524). The default error remains +0.484013 eV. New diffuse roots enter below the continued target: the continued default state is root 9, while the first independently classified Rydberg is root 7. These states must not be substituted by their energy order. Likewise, the fifth AVTZ pyrrole Rydberg tracks to AVDZ root 5, although a fixed variance-ratio family cutoff selects a different AVDZ ordinal. Tables retain overlap continuations and archive independent classifications separately.

The kernel change therefore explains the AVTZ uracil regression; larger diffuse freedom still affects its magnitude. AVDZ/AVTZ agreement alone does not establish diffuse-basis convergence or validate the fixed-family ordinal assignment. No uracil-specific correction has been introduced.

## Reproduction and archives

- `protocol.json`: fixed parameters and thresholds.
- `summary.json`, `states.csv`, `windows.csv`, `basis.csv`: all tracked comparisons, including failures.
- Per-case `result.json`: full spectra, assignments, decomposition, descriptors and window matches.
- `execution_provenance.json`: host, versions and hashes of source, references, native extension and archived vectors.
- `qualify_tda_extent_stability.py`: Oracle driver; historical reference archives read-only.
- `summarize_tda_extent_stability.py`, `plot_tda_extent_stability.py`: local aggregation and figure.
- Raw reference, checkpoint and eigenvectors remain in the isolated Oracle archive.
