# Relaxed-density PMM: common and cluster references

This is the current electronic application of the registered KeyMaker sampling
profile `solution-anharmonic-ensemble-pmm.v1`. The user authorized reference
calculations in vacuum, in a polarizable continuum model (PCM) for water, and
at the six existing indole hydration representatives, with 8/16/24 excited-state
checks, on 24 December 2026. Versions 2–4 remain diagnostic references.

## Fixed scientific choices

Use native Gaussian development version (GDV), the Tamm–Dancoff approximation
(TDA), H20/jun-cc-pVTZ, eight fixed reference geometries/environments and the
original twelve direct TDA controls. H20 is encoded as
`PBEPBE IOp(3/76=0800002000)`: 20% Hartree–Fock and 80% PBE exchange with full
PBE correlation. Preserve SCF Conver=10, MaxCycle=100, TDA Conver=8, UltraFine
and CPHF UltraFine. No geometry optimization, new MD, new clustering, force or
frequency calculation is part of this acquisition. The solute geometry is fixed.

Only VAC, PCM and C001–C006 may receive new electronic property calculations.
All ordinary MD frames, including the twelve predeclared controls, receive no
new SCF or excited-state jobs. Their electrostatic integrals may be evaluated
against stored reference densities.

## Reference acquisition and relaxed-density qualification

Reuse the completed native checkpoints through `%OldChk`, `Guess=Read` and
`TDA=Read`. Acquire a single bank of 24 excited states per reference. Request
`Density=Current`, which invokes the analytic Z-vector/CPHF property-density
response. Nuclear gradients are unnecessary. For PCM use IEFPCM/water and
explicit `NonEqSolv` on every TDA job: requesting a density must not silently
change the vertical-excitation protocol to equilibrium excited-state solvation.

Import **ALPHA CI DENSITY MATRIX**, the relaxed property density saved by the
native analytic-response path, with the restricted-spin factor checked against
the electron number. **ALPHA CI RHO(1) DENSITY MATRIX** is a distinct, unrelaxed
quantity and is never a substitute. Retain the native property density rather
than reconstructing a diagonal density from TDA amplitudes.

LINK owns `read_gdv_tda_checkpoint` and `read_gdv_relaxed_density`. Qualify the
geometry, basis metric, electron number, native current-density dipole, root
identity, signed amplitudes and source fingerprints. The occupied SCF orbitals
define S0 exactly when a current-density checkpoint omits its separate SCF array.
This ground-state identity is not an excited-state density approximation.

The campaign first qualifies VAC before launching other references. It then
prioritizes the La/Lb densities at all eight references, followed by complete
prefixes of 8, 16 and 24 states. At most 8×24=192 reference property jobs are
permitted; the first state job also acquires the shared 24-state bank. Existing
normal, qualified results are reused. Partial jobs are preserved and stop for an
explicit checkpoint continuation. Solver thresholds and the state budget cannot
be enlarged automatically.

## Electrostatic and operator ownership

APOC owns `matrix_apoc.electrostatic_pmm`. Its integral-only provider uses the
compiled [libcint](https://github.com/sunqm/libcint) engine in the existing
Gaussian-basis runtime. No alternate electronic solver is used. Importing the
Gaussian AO conventions reuses the established APOC/IOData adapter.

`V_i(mu,nu) = -sum_p q_p integral chi_mu(r) chi_nu(r)/|r-R_p| dr`.

Cache the exact AO potentials in a fixed basis, independently of wavefunctions,
state count, response densities, labels and representative selection. Lower-
triangle storage preserves all matrix elements. A new clustering reuses these
integrals, but its local-density contractions must be reevaluated. A scalar PMM
energy cache built with one density cannot be reused with a different density.

The local first-order excitation response is

`delta omega_s(i|c) = Tr[(D_s,c(relaxed)-D_0,c)(V_i-V_c)]`.

S0 must be subtracted. Nuclei remain fixed. At the representative the correction
is exactly zero. Use the same signed electrostatic operator for both terms.

## Fair comparison of response references

For all twelve controls compare three first-order predictions using the same
accurate centroid anchors and the same `V_i-V_c`: relaxed densities from VAC,
from PCM, and from the corresponding cluster. Thus the comparison changes the
response density, not the energy anchor. PCM supplies the solution-averaged
response density; do not add a PCM energy shift to an explicit-solvent shift.
Report direct TDA fluctuations, per-state MAE and signed errors.

Distinguish this anchored comparison from an absolute one-reference prediction.
An absolute PCM PMM calculation additionally requires the explicit native
reference reaction-field operator and its declared response convention before
any field replacement; missing field data must stop that route. A Fock-matrix
difference between independently relaxed SCF solutions is not that operator.

## Multistate PMM and state-count check

The corrected multistate route is
`matrix-apoc pmm --model relaxed-coulomb --molecule molecule.json
--reference reference.npz --frames frames.npz --output result.npz`.

It requires a qualified relaxed density for **every** retained excited state,
the ground density, reference kind, geometry and reference AO potential. The
diagonals are relaxed density differences; signed off-diagonal couplings use
the declared singlet-TDA transition-density approximation with exact Coulomb
integrals. This distinction must remain explicit. No missing auxiliary-state
density may be replaced silently by an unrelaxed one.

Include S0 and subtract its perturbed eigenvalue after diagonalization. Use
globally optimal overlap assignment, also for the 17- and 25-state matrices;
do not use a greedy assignment. The large-state implementation uses
[SciPy's assignment solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html).

Build nested 8/16/24 excited-state matrices from the common 24-state bank,
including S0 in each. For the same twelve controls and six representatives
report changes in La/Lb energies and member-minus-representative fluctuations
between successive spaces. Track La and Lb by transition-density character,
not energy order. State-count acquisition is not evidence of spectral convergence.
Report the actual differences; do not declare an uncomputed larger space converged.

## Evidence and execution

The executable acquisition owner is
`examples/indole_explicit_solvent/run_relaxed_pmm_references.py`. Its plan
allowlists the eight references and the state prefixes, binds the original
input/checkpoint provenance, and records the committed source revision. It
checks the compute host before any job. All numerical qualification and
electronic calculations run on Oracle or Mac Studio, never the laptop.

Prior twelve-control results with unrelaxed densities are retained as diagnostic
comparisons, not qualified relaxed-density predictions. In particular, adding
S0 alone did not repair the missing diagonal orbital response.

Physical precedents: [PyMM](https://doi.org/10.1021/acs.jctc.2c00767),
[beyond-dipolar PMM](https://doi.org/10.1039/C8CP04190C),
[indole PMM](https://doi.org/10.1021/acs.jctc.3c00221).
