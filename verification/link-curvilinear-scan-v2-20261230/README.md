# Curvilinear relaxed-scan input qualification

The Cartesian normal-mode shift from the accepted Q=1.0 uracil geometry to
Q=1.5 stretched a C-H bond beyond ORACLE's connectivity recognition range.
The original failed files remain in their original directory. LINK now uses
its existing nonlinear internal-coordinate inverse for the seed, retaining
all other internal values until the geometry is imported and validated.
The subsequent optimization still relaxes the same 29 transverse directions.

The corrected seed passes the unchanged ORACLE validation and retains all
12 covalent bonds of the preceding valid input. The C-H length is unchanged
to about 1e-14 angstrom. BFGS covariance, saved Gaussian checkpoint selection,
and the complete internal seed target were independently checked. The public
LINK and KeyMaker interfaces produce identical versioned preparation records.
20 targeted tests passed on Oracle. No new electronic calculation was used
for this validation; production continues within the existing finite plan.

Version 1 of the protocol and its frozen catalog are retained. The corrected
stage is link-relaxed-scan-hessian-continuation.v2 (LINK-owned). Failed inputs
cannot be reused merely because their geometry files already exist.
