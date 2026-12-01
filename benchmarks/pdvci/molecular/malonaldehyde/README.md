# Malonaldehyde tunnelling and the stretching VPT2 boundary

The transferred proton coordinate and the low-frequency transverse modes
remain in the reduced variational Hamiltonian. Ordinary X--H stretching
excitations are excluded from that space. At the published-PES minimum,
`minimum_stretch_vpt2.py` obtains their diagonal cubic and quartic constants
from the analytic Hessian at the reference and at positive and negative
single-mode displacements. The resulting VPT2 zero-point correction is
common to the two symmetry-equivalent wells, so it shifts their absolute
energies but does not change the tunnel splitting.

On the published PES, the four minimum X--H modes have harmonic frequencies
3025.5, 3209.7, 3247.7, and 3287.3 cm^-1. At a displacement of 0.035
mass-weighted bohr their total diagonal VPT2 zero-point correction is
-34.7171 cm^-1. The 0.025--0.050 step check spans -34.30 to -35.60 cm^-1;
none of these scalar corrections changes the splitting. The archived
six-low-mode, 16-channel reduced Hamiltonian gives 19.0528 cm^-1. The
published multidimensional DMC result on this PES is 21.0(4) cm^-1. This
is a reduced-Hamiltonian comparison, not a converged full-dimensional result.

`minimum_quartic_dvr.py` independently tests whether one quartic field at the
positive minimum, paired by symmetry, can replace the transverse PES. Its
saved diagnostic reproduces the relaxed one-dimensional scan to numerical
precision, but the transverse potential differs from the published PES by
up to 675.69 cm^-1 at the specified off-path controls. On the same 96 x 44
DVR grid it predicts 69.4130 cm^-1, while direct evaluation of the published
PES predicts 34.5950 cm^-1. The local quartic model therefore fails its
off-minimum control and must not be used as a physical tunnelling result.
The older nine-mode archive includes high-frequency stretching excitations
in its variational bath and is retained only as an algorithmic control.

The symmetry-connected primitive-LAM/14-SAM polynomial is saved in
`results/high_level_reference/hybrid_lam_sam_fit.json`. Both wells share one
fit through the molecular C2 operation; 37 independent path controls have a
maximum energy error of 1.76 cm^-1, and the 29 saddle/seam controls have a
maximum error of 0.34 cm^-1. Its adiabatic single-channel DVR gives 45.24
cm^-1 after the outer-wall convergence check. This number is a diagnostic,
not a physical splitting. The preliminary Gaussian-overlap channel test is
also explicitly rejected: one, five, and fifteen local channels give about
560, 305, and 258 cm^-1. That sequence has not converged and omits
two-quantum transverse channels and the mixed kinetic operators G(q,SAM).
It cannot be compared as a completed 15-dimensional calculation. The
validated reduced multichannel PES calculations above remain the splitting
results for this case.

The published PES source is identified in
`results/high_level_reference/metadata.json`. After obtaining that Fortran
source separately, `pes_eval_c.f90` provides the C interface used by the
diagnostic scripts. For example:

```sh
gfortran -O2 -fPIC -shared pes_malonaldehyde.f90 pes_eval_c.f90 -o libmalonaldehyde_pes.dylib
python minimum_stretch_vpt2.py --library ./libmalonaldehyde_pes.dylib
python minimum_quartic_dvr.py --library ./libmalonaldehyde_pes.dylib --compare-published
```
