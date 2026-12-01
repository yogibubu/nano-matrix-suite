# Response to the C3 symmetry report

Dear colleague,

Thank you for reporting the C3 failure with the Fe4S4 test case. I reproduced it
with the `test_C3.xyz` input. The C3v geometry and its ORACLE symmetry
assignment are valid; the failure was in the SMITH subgroup reducer. Release
0.1.0rc7 accepted only C1, Cs, Ci and C2 as reduced groups, so the explicit
request `symmetry_group = C3` was rejected even though the C3 rotations were
present in the frozen C3v operation set.

The correction makes the requested symmetry an explicit SMITH/LINK contract.
ORACLE now records the detected point group, the complete certified operation
set, and the standard subgroups recoverable from it. SMITH selects a subgroup
from those frozen operations and retains a closed set: for C3 this is E, C3^1
and C3^2, rather than one arbitrary rotation. LINK applies the same restricted
operation set when constructing its Cartesian projector, so it no longer
requires the perceived full group (C3v) to be identical to the selected group
(C3).

I tested the supplied geometry for all certified choices C1, Cs, C3 and C3v.
All SMITH builds and LINK projector constructions now complete successfully,
with deterministic operation counts of 1, 2, 3 and 6, respectively.

This fix will be included in the next release. The different GIC definitions
obtained after manually distorting the structure were a consequence of the
previous ambiguity in subgroup handling; they should now be reproducible when
the subgroup is declared explicitly. The Gaussian exporter has also been
updated: when the requested GIC subgroup is explicit, the generated route now
contains `Symm=(PG=<group>,Follow)`. This prevents Gaussian16 from redetecting
the higher Cartesian point group (for example C3v), rotating the geometry, and
then attempting to import a C3 ReadAllGIC chart. An explicit symmetry option
provided by the caller remains authoritative, and the finalized input is
checked by the ReadAllGIC validator before execution. Thus the conversion step
now preserves the SMITH atom ordering, selected subgroup, and GIC orientation
instead of silently replacing them with Gaussian's default symmetry choice.

Best regards,

Enzo
