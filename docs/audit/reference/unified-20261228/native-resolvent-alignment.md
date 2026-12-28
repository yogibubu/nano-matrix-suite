# Native Hamiltonian alignment with the retained Python owner

The user explicitly authorized this correction on 28 December 2026 after the
integrated comparison isolated a different treatment of a path with one selected
Fermi leg. The reference remains
`matrix_trinity.gvpt2_operator.GVPT2EffectiveOperator.second_order`.
No force-field tensors, resonance-selection policies, numerical-zero cutoffs or
denominator tolerances change.

For each shared intermediate state, the reference contributes half the cubic
product times the sum of the two independently admitted inverse denominators.
A selected leg contributes zero; selection of that leg does not remove the
other leg. An unresolved, nonzero, unselected pole still raises an error.
The native contraction, the direct spectator contraction and the reused
spectator coefficients now retain this same per-leg expression.

The accelerated assembly also selects its operator factory per solver call.
It no longer replaces the Python owner class globally and leaves that
replacement active after a benchmark. Sequential and parallel assembly tests
check the owner identity as well as energies, matrices and selected resonances.

The tests exercise kinetic derivatives, amplitude-cutoff crossings, Hermitian
reversal and shared spectator occupations. An explicit one-selected-leg case
checks that the formerly omitted contribution is nonzero and that both native
routes reproduce the independent Python owner at the existing tolerance.

This qualification concerns the mechanical effective operator. A separate
property-partition diagnostic in `test_virtual_fermi_partition.py` reveals a
remaining disagreement between the signed-mode property route and the native
property route for a declared fixed Fermi partition. Its failure is retained;
this mechanical correction does not qualify those molecular properties or the
complete unified release.

Mac Studio (Darwin arm64): 15 targeted mechanical/gauge/cold-sampling tests
passed, plus 30 CRP tests including the frozen-v1/v2 replay. The report bytes
and source digests accompany this record. The Linux native comparison is
recorded separately when complete; these results alone do not activate a
release.

The separate property diagnostic used frequencies (500, 700, 1200.2) cm-1
and a symmetric three-distinct-index cubic coefficient of 1.6 cm-1, which
is selected by the unchanged Martin criterion. The archived test's original
0.8 cm-1 coefficient is not selected at that criterion. At initial (0,0,2)
and final (0,0,3), with D1=(0.1,0.2,0.3), the signed-mode mechanical property
correction is approximately -1.46994, whereas the fixed-partition native
correction is 5.10191e-8. Inspection shows that the signed-mode constructor
receives direct finite-root exclusions but not the declared virtual Fermi
partition already passed to the reduced/native property owner. No correction
to that separate property procedure is included in this authorized change.
