# Pyrazine native S1 minimum and Adiabatic Hessian

This follow-up replaces the local VH frequencies as the experimental comparison.
All molecular and AH spectral calculations run on Oracle in the same isolated
snapshot as the previous pyrazine calculation. No production Hamiltonian,
optimizer, derivative implementation or fitted parameter is changed.

## Geometry and derivative result

run.py uses five fully symmetric coordinates and native analytic S1 gradients
in a reference BFGS search. It follows the original S1 root by APOC cross-AO
transition-density overlap against the original S0-geometry root. The selected
configuration space remains unchanged. Five iterations reach a Cartesian
maximum gradient 2.64e-9 Ha/bohr, root overlap .995122 and score margin .977273.
The minimum total energy is lower by .101143 eV than the S0-geometry total S1
energy. The subsequent complete 24-dimensional analytic Hessian is positive
in every vibrational direction: this verifies a full local minimum, not just
stability within the five optimized Ag coordinates.

The unique B1g vibration = nu10a is 906.7 cm^-1 in S0, 768.3 in VH and 749.0
in AH. It is a rank-one vibrational symmetry subspace, with the expected
out-of-plane CH pattern and unity S0/VH mode overlap. The projector and mode-map
consistency are archived in assignment_audit.json. There is no alternative B1g
normal mode to exchange with it. The Ag 6a counterpart becomes 585.0 versus
583 experimental; 2x16b becomes 559.8 versus 467. AH therefore improves one
spacing but worsens another. The remaining 10a discrepancy is not explained
by geometry relaxation; it does not by itself partition electronic-model,
anharmonic and nonadiabatic errors.

The two B2g modes are tracked by S0/vertical overlaps .9898, rather than given
experimental Wilson labels by rank. AH frequencies are 540.3 and 825.4 cm^-1.
The former identification of the lowest B2g mode as nu5 is withdrawn. The
2025 primary study DOI 10.1063/5.0280659 explicitly discusses historical 4/5
label inconsistencies (Appendix, page 9); the 517 cm^-1 experimental marker
is not used as an assigned-mode error. The previous interpretation archive
has been corrected accordingly.

## Independent curvature checks

The first warm-start energy differences had a 6.02e-10-Ha baseline mismatch,
which dominates the second difference at the smallest steps. Those original
controls remain in summary.json and are not counted as passed validation.
verify.py uses fresh calculators and SCF thresholds 1e-14 Ha / 1e-12 for
wavefunction and mixer. It compares reconverged energy and analytic-gradient
differences along the Cartesian-normalized B1g direction at .012,.006,.003,
.0015 bohr. Finest errors are 6.75e-8 and 3.34e-8 Ha/bohr^2; the gradient
sequence converges quadratically. See independent_curvature.json.

## AH model

spectrum.py uses stationary S0 and S1 fields and the actual minimum-to-minimum
Cartesian displacement. It constructs the Duschinsky map from the mass-weighted
Cartesian mode overlap. Both individual mode bases are orthonormal; J itself
has orthogonality error .000449 because it projects between different
vibrational tangent spaces. Its condition number is 1.000224; it is retained
in the existing invertible-map SATI model without polar replacement.
The exact S0 analytic transition dipole and its derivatives are transformed
with the same initial normal-mode phases. A constant +6.545663990650025-eV
posterior offset is applied only to the final gap. It affects no geometry,
gradient, Hessian or frequency. AH origin 3.383978 eV remains .444158 eV below
the published isolated-molecule origin. AH minus VH is +15.981 meV.
The initial electronic gap remains the native model, including its known
negative unshifted gap; no stable absolute electronic ordering is claimed.

Both 0/300-K TD spectra use sigma=80 cm^-1, 1024 fs, .25/.125 fs and 4097/8193
points. All window diagnostics pass, maximum step-halving contrast <6.3e-15.
Independent 0-K TI captures .999900925826 of the exact strength. The TI/TD
integral difference 9.90742e-5 equals the positive omitted TI strength bound.
Origin-relative AH/VH contrasts are .1132 at 0 K and .0787 at 300 K.
These spectra are vacuum AH; the previously archived water spectra remain VH.

## Reproduction

Use /example/compute-workspace/.venvs/matrix/bin/python, OMP_NUM_THREADS=1 and
OPENBLAS_NUM_THREADS=1. Run run.py then verify.py in the isolated snapshot.
For spectrum.py use SATI_SOURCE pointing to the existing
/example/compute-workspace/Documents/git/software/nano-MATRIX-lock-rovib-v01 checkout, then
run analyze.py. The native molecular phase and SATI phase use separate
processes, as in the previous archive. No new dependency is installed.
All inputs are in ../tda_vh_case_audit_20261022 and
../tda_vh_comparisons_20261022. run.py reuses minimum.npz when present;
trajectory history is preserved on restart. The minimum and fields, complete
TI occupation vectors, TD arrays, diagnostics, plots and source hashes are
archived. The figure/table in the main manuscript carry the physical result;
the SI records the protocol and precision controls.
