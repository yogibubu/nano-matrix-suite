# NIOBE architecture

NIOBE (**Numerical Inspection, Observation, Benchmarking and Exploration**) is
the generic inspection layer of MATRIX, named after Niobe in the Matrix saga.

NIOBE is intentionally independent of scientific owner packages. It consumes
generic arrays and versioned artifacts and produces projections, diagnostics,
statistics, mappings and reports. CYPHER, ORACLE, MIFUNE and other packages may
emit artifacts that NIOBE reads, but NIOBE never imports those owners.

The core package is NumPy-only. Plotting dependencies remain optional. KEYMAKER
registers NIOBE as the direct `niobe`/`matrix-niobe` executor with projection,
inspection, reporting and mapping capabilities.
