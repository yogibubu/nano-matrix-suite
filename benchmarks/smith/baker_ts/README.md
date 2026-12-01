# Baker transition-state geometries

This directory contains the 25 numbered Baker transition-state geometries used
by the MATRIX ORACLE/SMITH benchmark. Only the original transition-state
structures are included; the `*_downhill.xyz` variants are intentionally
excluded.

The coordinates are copied from the pysisyphus geometry library at commit
`a4ce10dd6d7fdcb3d813f1c730eb365d29041999`. MATRIX adds a metadata comment
line containing the benchmark charge and spin multiplicity.  Cases marked `*`
test optimization from a seed already reasonably close to the correct TS
basin, rather than global TS discovery from a remote single geometry.  Case
11* applies the
explicit `central_torsion_130` geometry protocol: the terminal group is rigidly
rotated about the central bond so that D(3,1,2,4) is 130 degrees and does not
start too close to the minimum basin.  These are source-data conditioning
protocols, not ORACLE or SMITH molecular exceptions.  Their values, provenance
and `optimization_from_near_ts_basin` scope are recorded structurally in
`manifest.toml`, the authoritative machine-readable index for future campaigns.

Source: <https://github.com/eljost/pysisyphus/tree/a4ce10dd6d7fdcb3d813f1c730eb365d29041999/pysisyphus/geom_library/baker_ts>

The imported data retain the upstream GPL-3.0 license; see
`LICENSE.pysisyphus-GPL-3.0.txt`.
