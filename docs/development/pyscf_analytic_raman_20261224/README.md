# Analytic complex Raman response with PySCF

The scientific owner is `matrix_pyscf.raman_gradient`.
`AnalyticTDAPolarizabilityGradient` accepts a converged, real, closed-shell
B3LYP or CAM-B3LYP RKS reference using conventional electron-repulsion
integrals. It does not start SCF. The complete singlet TDA space, both frequency
branches and the complex phase are retained. The API explicitly rejects DF
and continuum-solvent response rather than silently changing the reference.

```python
from matrix_pyscf.raman_gradient import AnalyticTDAPolarizabilityGradient

response = AnalyticTDAPolarizabilityGradient(converged_rks)
alpha, derivative = response.tensor_and_gradient(
    laser_nm=514.5, damping_hartree=0.0037,
)
# alpha: (3,3), complex, bohr^3
# derivative: (natoms,3,3,3), complex, bohr^3/bohr
# axes: atom, displacement Cartesian axis, dipole axis, field axis.
```

A supplied normal-coordinate tangent dR(bohr)/dQ contracts the first two
Jacobian axes. The resulting complex tensor can be passed to TRINITY's
existing Raman/SERS contraction. No fabricated signed displacement values
are needed for analytic data. Anharmonic property surfaces require higher
derivatives; this API implements first derivatives only.

The native PySCF XC quadrature and gradient convention is retained. The
operator is not replaced by a pole sum or a root-truncated calculation.
See `formulation.md` for normalization, orbital gauge and bilinear identities.
See `reuse.md` for the registry/owner/API reuse audit.

## Remote molecular qualification

`tools/benchmarks/verify_pyscf_analytic_raman.py` requires Oracle. It reuses the
archived pyridine geometry, four normal-coordinate tangents and jun-cc-pVTZ
basis, at 514.5 nm and gamma=0.0037 Hartree. The analytic and FD paths both use
conventional RKS/TDA, the same XC grid and convergence settings. One FD
magnitude, 0.035 angstrom sqrt(amu), is used; sign-reversing symmetry is checked
before electronic acquisition. Existing response/checkpoint files are reused.
The comparison threshold is 0.3% Frobenius error for the complete complex
tensor and for its imaginary part, separately for all four bands. It is a
fixed-step finite-difference control, not a machine-precision identity claim.

B3LYP is qualified first; CAM-B3LYP is qualified after the B3LYP result.
Algebraic tests independently perturb a model resolvent to check the singlet
factor, both branches, cross derivatives and complex bilinear products.

Optional `workers` and `worker_threads` arguments distribute the independent
quadratic gradient contractions. The default is serial. Parallel workers are
spawned, not forked from an OpenMP process, and restore the same converged
orbitals and numerical grid without running SCF. The nuclear orbital response
is evaluated alongside those contractions. Custom mean-field callbacks are
rejected by this parallel path. A separate Fock-matrix comparison of the
original/restored pyridine reference is provided in
`tools/benchmarks/verify_pyscf_raman_worker_reference.py`; it also runs only on
Oracle and requires an existing native SCF convergence record.

## Completed pyridine B3LYP control

At the common CAM-B3LYP structural/normal-coordinate reference, the B3LYP
**electronic response** was compared with its own B3LYP finite differences.
This is a derivative-implementation control, not a B3LYP geometry or frequency
benchmark. The recorded PySCF version is 2.14.0.

| Band | Complex tensor error (%) | Imaginary-part error (%) |
| --- | ---: | ---: |
| 1 | 0.00691 | 0.01321 |
| 12 | 0.00146 | 0.00461 |
| 9a | 0.02061 | 0.01990 |
| 8a | 0.02365 | 0.04925 |

Errors are relative Frobenius norms at the single stated finite-difference
step. `results/b3lyp-qualified-control.json` retains the full analytic Cartesian
Jacobian, the four contractions and eight signed response records. The native
quadrature convention is retained; the maximum Cartesian translation residual
is 5.10e-4 atomic units and is stored without projection or correction. Matching
four mode contractions does not qualify every Cartesian direction or higher
property derivatives.

`verify_pyscf_analytic_raman.py export` packages a passing control with its
native SCF signature and raw real/imaginary tensors. It refuses to export a
failed comparison. The atomic coordinates, masses, four coordinate tangents
and basis coefficients are included under `results/`, allowing reproduction
without the program that originally generated the structural reference.

The native AO-screening masks (`non0tab` and `screen_index`) are transferred
with coordinates and weights. The full pyridine reference-transfer control
includes a zero-excitation native TDA gradient, not only a Fock comparison.
The recorded maximum differences are 9.24e-14 Hartree for Fock and 2.05e-14
atomic units for that gradient, with zero SCF cycles. See
`results/worker-reference-gradient-check.json`.

The molecular benchmark saves the six field-response vectors before starting
nuclear derivatives. Reuse requires the exact SCF signature, checkpoint
checksum, optical parameters and response-owner source checksums. Existing
signed points remain individually checkpointed and locked during acquisition.

## Completed pyridine CAM-B3LYP control

The same conventional-integral reference and signed geometries qualify all
four complex Raman tensors. No geometry, basis, damping, force field or
acceptance threshold was changed. The complete native matrix is assembled
once per signed point and used as a cache for the same GMRES operator.
Native and assembled reference tensors agree to 1.87e-14 relative.

| Band | Complex tensor error (%) | Imaginary-part error (%) |
| --- | ---: | ---: |
| 1 | 0.00573 | 0.00633 |
| 12 | 0.00074 | 0.00262 |
| 9a | 0.01912 | 0.01597 |
| 8a | 0.02612 | 0.05135 |

All eight signed records and the full analytic Cartesian Jacobian are retained
in `results/cam-b3lyp-qualified-control.json`. The maximum complex-tensor and
imaginary-part errors are 0.02612% and 0.05135%, respectively, at the single
0.035 angstrom sqrt(amu) finite step. These are first-derivative, fixed-model
qualification results; they do not certify higher property derivatives.
