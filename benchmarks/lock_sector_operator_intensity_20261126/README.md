# Sectorwise rotational contractions and molecular intensity control

The existing translation-field validator, quadrature basis, grid projector,
rotational workspace, transition builder and spectral-subspace transport owners
are reused. No electronic acquisition or internal eigenbasis rebuild is needed.
The molecular replay loads the archived 576-state methyl/skeletal checkpoint.
The full contraction reference is frozen from commit e342f7bd7.

Rotational weak operators are contracted inside each exact translation sector.
The same route covers linear/quadratic rotation, scalar quartic/sextic
corrections, momentum-squared rotational metrics, cubic rotational couplings
and momentum anticommutators. Derivative bra vectors retain the original weak
operator ordering. Each sector is stored contiguously for the matrix products.

The dipole acts by pointwise multiplication, without allocating a square
grid-diagonal matrix. Its three components are contracted together inside a
sector for a general invariant field. A constant dipole reuses the numerical
overlap, rather than assuming an exact identity matrix. Noninvariant test
fields retain the complete projection between sectors. The independent small
controls compare against explicit diagonal operators and all typed weak fields.

## Molecular protocol

The archived axis012 Gaussian checkpoint supplies a permanent dipole. The
archived geometry alignment rotates it into the fixed frame of the saved
molecular field. Both calculations use this same *constant* molecular dipole;
this is a numerical integration control, not a new two-coordinate dipole model.
Its source hash, components and frame are recorded. No new electronic input is
prepared. Rotation is solved through J=4 with the same states and operators;
line strengths and native thermal intensities are compared at 20 K.

The matrix-contraction comparison uses the same eigenvectors to separate
operator changes from arbitrary choices inside a quasi-degenerate eigenspace.
Independent diagonalizations are also compared. The existing projector-span
transport at a 10 Hz gap tolerance identifies complete near-degenerate spaces
without replacing physical eigenvectors by transported mixtures. Their summed
transition strengths are checked, including self-block norms with the
zero-frequency diagonal elements. Raw line comparisons are retained as well.

The full-projection dipole reference already uses pointwise multiplication to
avoid an unnecessary dense-grid allocation during the benchmark. Its timing
is a comparison of complete versus sector contractions, not a measurement of
the old dense-diagonal implementation. Rotational contraction timings are
medians of three runs with 16 requested BLAS threads on the verified host.

## Verified outcome

The same 1,431 transitions are present in both calculations. On this host the
rotational coefficient matrices and level/frequency arrays are identical.
The maximum dipole-matrix difference is 1.56e-15 au; line strengths differ by
at most 1.43e-14 (1.61e-15 of the peak), and native 20 K intensities by at most
6.04e-14. The total thermal intensity agrees to about 1.2e-15 relative.
The 946 resolved projector-span strengths agree within 9.77e-15; complete
self-block norms agree within 2.85e-14. The minimum principal overlap is
0.9999999999999986. The near-1-Hz intra-span line is retained explicitly in the
raw records; its thermal intensity is about 2.10e-20 in both calculations.

Three-run median rotational contraction times are 3.038 s for full projection
and 2.815 s for sectors (7.3% lower). Dipole projection takes 0.506 s and
0.327 s in the recorded executions (35% lower). The comparison excludes any
advantage from eliminating the old dense grid-diagonal temporary, because
the independent full reference also uses pointwise multiplication. Times
characterize this frozen input and execution environment.
