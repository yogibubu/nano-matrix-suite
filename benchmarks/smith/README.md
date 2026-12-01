# SMITH scientific benchmarks

`benchmark_sonic_contracts.py` is a deterministic smoke benchmark for the
SONIC conditioning and mass-aware metric contracts. It is not a performance
claim for production molecules. Future additions must include molecular
fixtures and report rank, condition number, derivative residuals, symmetry-path
overlap and chart failures.

Example:

```bash
python benchmarks/smith/benchmark_sonic_contracts.py --sizes 6 12 24
```
