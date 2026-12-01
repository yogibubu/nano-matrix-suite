# NIOBE

NIOBE is a MATRIX inspection and exploration tool named after Niobe from the
Matrix saga. Its internal expansion is **Numerical Inspection, Observation,
Benchmarking and Exploration**. It consumes numerical arrays and
versioned artifacts without importing CYPHER, ORACLE, MIFUNE or other scientific
owners.

The core is NumPy-only. Plotting integrations are optional and deliberately
kept outside the numerical/reporting contract.

```python
from matrix_niobe import pca_report, inspect_array

projection = pca_report(descriptors, components=3)
summary = inspect_array(descriptors)
```

CLI examples:

```bash
niobe inspect descriptors.npy summary.json
niobe pca descriptors.npy pca.json --components 3 --standardize
```
