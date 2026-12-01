# NH3 non-Abelian ESALC-I/ESALC-C control

Run `python -m benchmarks.trinity_esalci_nh3_b3lyp.compare` from the monorepo.
The script optimizes NH3 with G16.C02 at B3LYP/6-31G(d) if the optimized
checkpoint is absent, projects its geometry onto exact C3v, and acquires
analytic Cartesian Hessians and dipole Jacobians. It uses only the reference
and the two single-mode displacements at h = 0.16 for each of six modes and
each ESALC chart. Cached electronic points live in
`/tmp/matrix-nh3-b3lyp-points` and are keyed by route and geometry.

For the manuscript control, run
`MATRIX_NH3_GRID=SuperFineGrid python -m benchmarks.trinity_esalci_nh3_b3lyp.compare`.
The saved `comparison_superfinegrid_h0.160.json` records both raw and C3v
projected PT2D polyads, frequencies, IR strengths, a hot-band sum, and the
real-to-circular transition-moment closure. The C3v projection acts on the
real effective polyad Hamiltonian. Complex amplitudes appear only in the
optional final circular representation.

The same cached field now yields rotation--vibration constants for ESALC-I
and ESALC-C through one TRINITY contraction: equilibrium and ground-state
rotational constants, DeltaVib, mode-resolved alpha, and the quartic
centrifugal-distortion tensor (including its conventional pair-axis form).
Only geometry-based full-metric points are added; the benchmark requires zero
new G16 points. At SuperFineGrid h = 0.16, the largest I/C difference is
0.000261 cm^-1 for DeltaVib and 4.34e-8 cm^-1 for diagonal distortion.
The rotational principal-axis gauge is fixed within degenerate subspaces.

The UltraFine step controls at h = 0.08, 0.16, and 0.24 are retained as
diagnostics. The unprojected E splittings vary strongly with grid and step;
they are not physical predictions. The largest projected ESALC-I/C
fundamental difference is 5.021 cm^-1 for the A1 stretching root, so this
single-mode stencil does not certify quantitative equivalence of every
Fermi-polyad root. A separate G16 `Freq=Anharmonic` run at the same nominal
level reported warnings in the third/fourth energy derivatives and symmetry
analysis; its bands are not used as an independent numerical target here.

The gauge diagnostic in `a1_fermi_common_gauge` isolates the three-state
`A1` Fermi subpolyad (one fundamental plus two two-quantum states). It
transports the ESALC-I cubic couplings into the ESALC-C harmonic gauge and
rebuilds the second-order diagonal before diagonalization. At h = 0.16 its
lowest root is 3237.679 cm^-1, versus 3237.699 cm^-1 in ESALC-C: the
remaining difference is 0.021 cm^-1. SuperFineGrid controls at h = 0.08,
0.16, and 0.24 give differences of +0.012, -0.021, and -0.068 cm^-1.
These are Fermi-only roots; the degenerate Darling--Dennison entries of the
six-state polyad are not transported by this diagnostic. Filling mixed G''
from geometry-only pair points reduces the untransported full-polyad A1
difference from 5.021 to 4.033 cm^-1 without additional QM Hessians.

The `full_six_state_common_gauge` control transports both the Fermi and
degenerate-partner Darling--Dennison matrix elements. It uses the same 25
electronic points as the single-mode run; the mixed metric derivatives come
from geometry-only pair displacements. The quadratic chart generator acts on
both the cubic and quartic-order effective Hamiltonian, including its
external-state contribution and ground-state correction. The complete C3v
action then projects the six-state matrix in a Cartesian-anchored real gauge.
At SuperFineGrid h = 0.16 the largest ESALC-I/C difference among all six
roots is 0.033334 cm^-1, and both degenerate E pairs close to numerical
precision. The transported 2E Darling--Dennison partner coupling is
-5.1812 cm^-1 in ESALC-I and -5.1797 cm^-1 in ESALC-C. The benchmark
records the full matrices and all six roots.
The general transport implementation accepts any complete finite real
orthogonal point-group representation; a separate test exercises the
24-element non-Abelian octahedral group and verifies invariance under a
rotation of the reference partner basis.

The normal `solve_sonic_gvpt2` path now accepts a chart connection and the
complete group action. It closes each selected resonance component under
the group, transports it, and maps its eigenvectors back to the native
occupation basis for second-order property mixing. On NH3 this automatic
route reproduces the six directly transported energies. The corresponding
ground-origin IR strengths (ordered as the six roots) are
`[1.6422, 0.2956, 0.2955, 0.5768, 1.4003, 1.4006]` km/mol for I and
`[1.5358, 0.2627, 0.2627, 0.6682, 1.4180, 1.4182]` km/mol for C.
Their E-pair sums are independent of partner orientation, but the I/C
intensity differences persist at steps 0.08, 0.16, and 0.24 when only the
polyad eigenvectors are transported. The `full_second_order_chart_transport`
control also derives the cubic chart jet from the same geometry maps and
transports F3/F4, G'/G'', and dipole D1/D2/D3 before PT2D. At SuperFineGrid
h = 0.16 the maximum difference from the direct ESALC-C calculation across
the six-state polyad is 0.033334 cm^-1 in root energy and 0.001043 km/mol
in ground-origin IR intensity. No additional electronic Hessians are used.
These residuals measure the finite stencil and truncated-field comparison;
the transported and direct spectra are not asserted to be mathematically
identical at finite displacement.
