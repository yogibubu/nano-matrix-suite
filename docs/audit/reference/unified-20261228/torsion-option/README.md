# Explicit retained torsion construction

User authorization: restore the previous GFN-FF torsional construction as an
explicit option, preserving ARCHITECT's canonical default and ZAFF0–ZAFF4.

`compile_gfnff_synthon_torsion(..., construction_policy="gfnff-neutral")`
selects the byte-identical retained procedure identified in `provenance.json`.
The default remains `oracle-chemical`; an unknown selection or a retained
selection combined with an ORACLE chemical rule raises `ValueError`.

ARCHITECT exposes the option as `torsion_construction_policy` in both
`compile_zaff_seed_model` and `build_zaff_seed_force_field`. The seed compiler
preserves the returned runtime atom order in its dihedral and all three radial
factors, stores the chemical order separately, and records the selected policy.
The shared serialized-field runtime and canonical field calibration are reused.
This option selects the source torsional prior; it does not recreate an older
complete force-field release or change the default hierarchy/calibration.

Before implementation the preserved procedure passed the original four
construction controls in isolation on Mac Studio. The integrated controls
subsequently pass 6/6 on Darwin arm64 and 6/6 on Linux x86_64. They cover neutral
charge transfer, metal versus nonmetal periodicity, radial damping and atom
order, default selection, rejection of mixed policies, serialization and an
independent directional energy/gradient check through the existing runtime.
The XML reports are retained alongside this record. These are targeted checks,
not qualification of the complete suite.
