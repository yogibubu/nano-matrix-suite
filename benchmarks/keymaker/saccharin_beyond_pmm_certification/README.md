# Saccharin/DMSO Beyond-PMM certification

This directory contains the frozen output of
`tools/campaigns/saccharin_beyond_pmm_certification.py` for the immutable
KEYMAKER fixed-solute trajectory `MOLECULAR_DYNAMICS-58-molecules`.

The trajectory contains 2,000 frames, a 17-atom saccharin solute, and 57
four-site DMSO molecules.  Every tenth chronological frame is excluded from
adaptive splitting and used as an independent control.  The retained-root
projected Hamiltonian is certified against full resident MATRIX-GFN2/sTDA
fluctuations; absolute excitation energies are supplied by cluster-specific
accurate references and are not inferred from resident absolute roots.

- `certification.json` records the KEYMAKER hashes, clustering contract,
  residuals, gradient checks, and timings.
- `certification.arrays.npz` stores labels, representative indices, full and
  projected roots, residuals, overlap margins, and control indices.

The frozen acceptance thresholds are 150 meV for the maximum root residual
and 40 meV for its root-mean-square value.  Reproduction requires the original
KEYMAKER run directory and can reuse a full-calculation cache:

```bash
python tools/campaigns/saccharin_beyond_pmm_certification.py RUN_DIRECTORY \
  --output certification.json --cache certification.full-cache.npz --workers 4
```
