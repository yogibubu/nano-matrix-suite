# Common-vacuum PMM with exact electrostatic integrals

Current relaxed-density production protocol: [application version 5](../apoc-relaxed-electrostatic-pmm.v5/README.md). This earlier application is retained for diagnostic replay.

The user authorized replacing the atomic Mulliken potential projection with
exact electrostatic integrals on 24 December 2026, keeping the isolated-solute
electronic reference and requiring no new QM calculations on solvent frames.
This application preserves `apoc-common-reference-pmm.v2` and its data for the
controlled comparison. It does not change MD, clustering, direct TDA geometries,
H20, jun-cc-pVTZ, or native electronic convergence thresholds.

## Electronic and numerical ownership

LINK imports the already completed Gaussian development version (GDV) reference
through `matrix_link.electronic_pmm.load_gdv_pmm_integral_context`. APOC's existing
Gaussian-basis convention adapter reconstructs the explicit basis using
[IOData](https://github.com/theochem/iodata). Native full-precision GDV orbitals
are transported with its signed AO permutation and normalization. Native GDV
transition dipoles and the MO metric independently qualify the transport.

APOC owns `matrix_apoc.electrostatic_pmm`. Its integral-only numerical provider
is the compiled [libcint](https://github.com/sunqm/libcint) library accessed
through the existing Gaussian-basis runtime, also used by SPARKS. Neither an SCF
kernel nor a TDA/TDDFT solver is invoked by this path. This numerical integral
provider does not replace GDV as the electronic-structure backend.

For external point charges, use the spatial AO matrix

`V(mu,nu;i) = -sum_p q_p(i) integral chi_mu(r) chi_nu(r)/|r-R_p(i)| dr`.

The minus sign is the electron charge. No population analysis, density fitting,
point-multipole approximation or additional quadrature is substituted for these
Gaussian integrals. Native integral-engine precision is retained in float64;
point batches bound memory. Independence of batch size is tested against
separate nuclear-attraction integrals.

Project this one-body operator onto the retained signed, spin-adapted TDA
amplitudes through the particle term minus the hole term. The frozen SCF ground
response and nuclear interaction are common identity terms and cancel in this
excitation-only comparison. Rediagonalize, assign states by common-vacuum overlap
and save absolute energies and signed vectors. This first operator comparison
retains the same eight excited states as version 2. Inclusion of ground-state
mixing is a separate, explicitly declared change of the retained space.

## Cache and cluster correction

The physical cache identity binds the integral basis, full signed electronic
reference, frame coordinates, point charges, units and model version. Cluster
labels, representative choices and accurate anchor energies are absent from
that identity. Preserve old caches; refuse reuse if physical inputs differ.

CYPHER's unchanged reducer applies

`E_corrected(i) = E_QM(c_k) + E_PMM(i) - E_PMM(c_k)`.

The same approximate Hamiltonian evaluates member and sampled representative.
Changing a partition reuses cached values for the same frames. New accurate
anchors are needed for newly selected representatives if not already available.

## Qualification before full-trajectory evaluation

First evaluate the six existing representatives and twelve predeclared direct
TDA controls, using the existing completed checkpoints for the latter. Report
member-minus-representative changes and MAE for Lb and La. Numerical validation
does not establish the adequacy of the frozen electronic response approximation.
No coefficient may be fitted to these errors.

An additional diagnostic evaluates the homogeneous-field dipolar expansion at
the molecular center of mass using exact AO position integrals. It preserves
the same eight-state space for a controlled electrostatic comparison. It is not
a reproduction of all the state-space and atom-based choices of published PMM
applications.

The published framework uses dipole matrices; atom-based variants combine
state-specific diagonal charge distributions with off-diagonal dipolar terms:
[PyMM, JCTC 2023](https://doi.org/10.1021/acs.jctc.2c00767),
[beyond-dipolar PMM, PCCP 2018](https://doi.org/10.1039/C8CP04190C), and
[indole PMM, JCTC 2023](https://doi.org/10.1021/acs.jctc.3c00221).
A recent application reports ground-to-excited dipoles while neglecting
excited-to-excited transition dipoles:
[flavin PMM, JPCB 2026](https://doi.org/10.1021/acs.jpcb.5c05331).
These are physical approximations to compare, not evidence that a dipolar
truncation must improve any particular solvent-shift calculation.

## Public tool

`matrix-apoc pmm --model exact-coulomb --molecule molecule.json
--reference reference.npz --frames frames.npz --output result.npz`

The molecular and numeric reference artifacts must come from the same qualified
LINK export. `frames.npz` supplies point-charge coordinates in bohr and charges
in elementary-charge units. The legacy `atomic-mulliken` option remains explicit
for replay of the retained version-2 comparison.
