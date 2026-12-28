# Oracle verification of the saved-space PySCF interface

24 December 2026. Runtime: Linux x86_64 on Oracle, PySCF 2.14.0.

The verified public entry point is
`PySCFComplexPolarizability.from_response_blocks`. This replay consumes the
existing PySCF A/B response records in exactly their saved orbital window and
Cartesian symmetry sector. No SCF, orbital optimization or parameter fit was
performed. SHA-256 checks before and after the replay confirm that the geometry,
orbital checkpoint, response matrices and reference curves stayed unchanged.

The references are neutral fixed tetrahedral Ag20 and Au20, CAM-B3LYP/def2-SVP
with its ECP, the existing (99,590) numerical grid and
`def2-universal-jkfit` density-fitting convention. The selected x dipole sector
contains orbital gaps up to 80 eV. By the established tetrahedral symmetry its
alpha_xx is the isotropic response reported in the reference. This check is not
an independent calculation of all nine tensor components for a general molecule.
The interface marks this partial tensor and forbids exporting it as a full
Cartesian Raman tensor.

| Metal | Excitations | Reference alpha (bohr^3) | Interface alpha (bohr^3) | Relative alpha error | Relative spectral L2 error |
|---|---:|---|---|---:|---:|
| Ag | 9606 | 1715.224311598 + 208.685715846i | 1715.224310388 + 208.685713580i | 1.487e-09 | 7.443e-14 |
| Au | 12630 | 1333.115298293 + 66.509294667i | 1333.115297777 + 66.509294108i | 5.701e-10 | 4.733e-14 |

The residual alpha difference comes from the wavelength-to-hartree conversion:
the existing interface uses 45.5633525/514.5, while the reference used the
higher-precision hc/eV and hartree/eV constants. Neither the wavelength nor the
damping (0.0037 hartree) was changed. The 1–6 eV spectral grid, 1001 points,
normal-distribution width 0.10 eV, absolute strengths and both frequency branches
are identical.

The polarizability was evaluated through the interface's damped linear solve.
The spectrum was evaluated using the existing `solve_tda` helper with the A
matrix and dipoles supplied by the interface. This verifies interchange,
normalization and contraction conventions; it is not an independent validation
of the electronic theory.

Reconstructed checkpoint orbitals reproduce the saved orbital gaps exactly.
Within degenerate subspaces their basis can rotate; individual dipoles can
therefore change, even in magnitude. Summed dipole strengths grouped by the
unchanged gap agree below 9e-13 atomic units squared. The archived matrices and
dipoles were retained together in their original common gauge.

The remote replay took approximately 43 s for silver and 92 s for gold. These
are verification timings on saved data, not end-to-end electronic-calculation
costs. The 26 targeted synthetic and reader regression tests also pass.

Run the replay only on the approved Oracle host:

    python tools/benchmarks/verify_pyscf_metal_interface.py Ag REFERENCE_ROOT OUTPUT
    python tools/benchmarks/verify_pyscf_metal_interface.py Au REFERENCE_ROOT OUTPUT

REFERENCE_ROOT must contain the existing `compare_response.py`,
`compare_tda_response.py`, `projected_tddft.py`, `windowed_tddft.py`, checkpoints,
matrices and reference spectra. The script reuses these original helpers and
does not launch electronic jobs. Full machine-readable comparisons and source
fingerprints are in Ag-verification.json and Au-verification.json. The plotting
curves and execution logs are retained with the manuscript supporting data.
