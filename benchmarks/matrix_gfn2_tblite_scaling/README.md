# MATRIX-GFN2, TBLite, and native-xTB comparison

This benchmark is launched only through the authorized KEYMAKER calculation
gateway.  `keymaker_gradient_audit.py` compares each analytic gradient with a
central finite difference of that engine's own converged energies.  The step is
`2e-4` bohr and all calculations use one authorized numerical thread.

The audit exposed an extra square in the compiled dense ATM angular factor.
Before correction, the maximum MATRIX analytic/finite-difference discrepancy
was `5.5201e-4` hartree/bohr.  The corrected kernel gives `1.4721e-8`.
TBLite 0.7.0 gives `1.9394e-8`.  The analytic gradient printed by native xTB
6.7.1 gives `1.1288e-2`; its converged energies, rather than that diagnostic
gradient, are therefore the independent xTB reference.

`keymaker_matched_resident.py` measures the fixed-density separated-water
series.  MATRIX-GFN2 and TBLite retain a resident calculator and electronic
restart.  Native xTB is explicitly a complete executable process per sample;
its numbers include process startup and must not be described as resident
library latency.  Setup and the first warm-up evaluation are excluded for the
two resident engines.  Every reported value is the median of nine complete
energy-plus-analytic-gradient samples.

The consolidated, provenance-bearing result is
`results/matched_comparison_20260925.json`.  Raw KEYMAKER request,
authorization, log, and result directories remain local and are ignored.

`keymaker_molecular_dense.py` is the complementary small/mid-size molecular
benchmark.  It certifies one connected component, molecular formula, and total
atom count before timing each structure.  In particular, sucrose is the
covalently connected C12H22O11 molecule (45 atoms); dot-disconnected SMILES are
rejected rather than timed as molecular calculations.
