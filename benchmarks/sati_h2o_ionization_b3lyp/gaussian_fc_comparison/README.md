# Completed same-checkpoint l718 comparison

`compare_completed.py` reads the two already approved l718 AH-FC executions
and the original B3LYP H2O/H2O+ formatted checkpoints on verified Oracle.
It never submits an electronic calculation or changes a keyword.

The archived runs report 298.15 K despite the requested zero. The TD output
contains separate 0 K and 298.15 K columns on a different FFT grid. The
comparison uses the actual 298.15 K column, not the zero-temperature column.
The TI component-decomposition table following the total profile is excluded.

Absolute molar extinction is constructed from unit-dipole nuclear FC factors,
the photon-energy prefactor and physical constants. There is no peak/area
normalization, origin adjustment, or computed photoionization continuum here.
The returned errors distinguish native versus l718 TI, native versus l718 TD,
and the two external default executions. These default TD controls are not
claimed to be a converged external TD reference.
