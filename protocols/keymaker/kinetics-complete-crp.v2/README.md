# Complete resolved CRP, implementation revision 2

Approved by Vincenzo on 28 December 2026 for integration of the existing owners.
The assembly equations, physical thresholds, request/result formats and numerical
tolerances are unchanged. The new implementation lock binds the integrated
source files, including conservative grain averaging and the extended native
rotor. Upstream SAM, LAM and rotation qualifications remain mandatory.

The v1 manifest and implementation lock are retained byte-for-byte as historical
resources; new KeyMaker requests resolve to v2. Numerical regression compares
the frozen v1 assembler and flux classes with v2 at identical sector inputs.
