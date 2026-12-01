# Frozen GDV/SONIC Baker reference charts

This directory is the immutable replay corpus for the 25 Baker transition-state
optimizations reported for the GDV optimizer with SONIC coordinates.  The
files under `charts/` are frozen enriched-XYZ artifacts for the accepted
Gaussian ReadAllGIC inputs; they must not be regenerated from the current
ORACLE/SMITH implementation.

`manifest.tsv` records three independent identities for every case:

- the complete enriched-XYZ byte stream;
- the geometry-independent frozen SONIC definition;
- the ordered Cartesian geometry.

The accepted GDV iteration count is provenance, not a convergence assertion
for LINK.  Cases 02, 09 and 10 come from the final locality/terminal-seed
campaign; all other cases come from the accepted static-protocol campaign.

Case 20 is intentionally retained exactly as used historically.  Its selected
chart contains only one member of a linear-bend component pair and is therefore
rejected by the current global indivisibility invariant.  It is a provenance
fixture, not an authorization to add legacy compatibility or weaken that
invariant.
