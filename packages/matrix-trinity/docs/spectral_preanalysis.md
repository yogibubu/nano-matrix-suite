# Spectral preanalysis in TRINITY and SATI

Huang's eigenstate-free preprocessing (DOI: 10.1021/acs.jctc.6c02112)
motivates finite-space population estimates, source moments and full trial
overlaps. Oenen, Das and Rauhut's auxiliary-state pruning (DOI:
10.1063/5.0362628) motivates screening inexpensive correlated-state groups
before preparing accurate states. These are optional planning controls.

Run the registered owners with:

```sh
matrix-keymaker --spectral-preanalysis request.json \
  --spectral-preanalysis-output result.json
```

Use request schema `matrix.trinity.spectral_preanalysis_request.v1` for
TRINITY or `matrix.sati.spectral_preanalysis_request.v1` for SATI. The frozen
protocols are `trinity-spectral-preanalysis.v1` and
`sati-spectral-preanalysis.v1`. TRINITY delegates numerical work to its
PDVCI backend; SATI uses its vibronic owner in the existing Python package.

An archive request supplies `hamiltonian_npz`, `hamiltonian_sha256`,
`sources_npz`, `sources_sha256` and `maximum_bytes`. The Hamiltonian is either
the dense array `matrix_cm` or CSR `data`, `indices`, `indptr`, `shape`;
`sources` contains column vectors in exactly that space and scalar product.
All energies are in cm^-1. Optional `filter_energy_cm: [real, imaginary]`
and `krylov_steps` request full filtered-source overlaps. The imaginary filter
energy is a numerical parameter, independent of the physical linewidth.
Full overlap eigenvalues diagnose redundancy; the routine removes no vector.

Only TRINITY accepts `window_count`, with explicit `window_cm`, `probes`,
`krylov_steps` and `seed`. Its stochastic standard error measures probe
sampling, not finite-Krylov bias or molecular completeness. Check both probe
number and depth independently. An unweighted count in a thermofield space
does not measure optical intensity, so SATI requires source-weighted controls.

SATI also accepts saved `packet_contractions`, identified by the original
`operator_sha256`: `source_norm2`, `image_norm2`, `cross_real_imag`,
`action_error` and optional `energy_offset`. They give moments zero through
two and their action-error bounds without another Hamiltonian action. The
projector propagator records these contractions at the first new step of a
run or restart, restoring optical-source normalization and the carrier.
Moments describe dipole strength before broadening and photon weighting.
They are not tensor Schmidt ranks or molecular-basis convergence tests.

For saved inexpensive auxiliary Hamiltonians, `proxy_screening` supplies
`initial_indices`, `candidate_groups`, `grid_cm`, `sigma_cm`,
`energy_tolerance_cm` and `strength_tolerance`. Groups are tested against the
same initial subspace; coupled partners can be tested together. Root matching
uses the full overlap. Reports include maximum and third-quartile energy
changes, target-strength changes and integrated profile changes. An energy
or strength change above the supplied bound recommends retaining the group,
including an optically dark partner that redistributes allowed intensity.
The caller supplies the existing screening tolerances; none are fitted here.
This is one-pass proxy preselection, not a replacement for the final
iterative selected-state solver. No accurate auxiliary states are calculated
and no physical Hamiltonian, final root selection or promotion rule changes.

The code tests use independent dense references, grouped resonances, dark
intensity-borrowing partners, checksums and both KeyMaker owners. Final
spectra still require their existing residual, basis, thermal, property and
profile checks. A preanalysis report always leaves `spectrum_qualified` false.
