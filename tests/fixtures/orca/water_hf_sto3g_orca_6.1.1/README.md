# ORCA APOC population fixture

- Program: ORCA 6.1.1
- Method/basis: RHF/STO-3G, TightSCF
- Charge/multiplicity: 0/1
- Energy: -74.963063130292 Eh
- Conversion: `orca_2mkl water -molden`
- Generated on `oracle.example.invalid` on 2026-07-18.

The Molden file deliberately retains ORCA's normalized primitive coefficients.
It therefore exercises APOC's ORCA-to-common-AO normalization path rather than
using a PySCF-native Molden file.

At grid level 4 the reference APOC results are:

- CM5: `[-0.57148821, 0.28574411, 0.28574411]`
- Mayer O-H: `0.95420061`, `0.95420061`
- electron count: `10.00000000`
