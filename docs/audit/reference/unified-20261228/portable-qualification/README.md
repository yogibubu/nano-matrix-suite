# Portable qualification controls

The shared test runner no longer schedules an automatic traceback after 180 s.
Native sampling identified a CPython delayed-traceback thread stuck inside
`dump_traceback`, while the completed test waited in
`cancel_dump_traceback_later`. The same two column-support controls complete
in 202.87 s with delayed traceback disabled. This is diagnostic instrumentation,
not an execution limit, scientific convergence criterion or test assertion.
Crash traceback handling and all numerical assertions remain active.

The archived H2CO surface failed to compile on Oracle's GCC 8 because it used
the GCC-10-only legacy argument flag and Darwin-only library linkage. The
existing guarded compiler procedure in `qualify_public_pes` is now shared by
its generic surface and H2CO adapter. Darwin retains its original compiler
options; Linux uses the existing ELF shared-library option. The Fortran source,
coefficients, wrapper arithmetic, units and two original energy references
are unchanged. The original Darwin procedure was replayed first (four tests
passed). The two reference energies pass the unchanged 1e-10-hartree gate on
both platforms, as recorded in h2co-darwin.xml and h2co-linux.xml.

The retired-name audit excludes only two immutable before-cutover runtime
records, which must retain their actual historical package names. Every other
scanned source and documentation path remains subject to the original rule:
only the compatibility adapter may contain the retired name. The corrected
static contract passes in provenance-name.xml.
