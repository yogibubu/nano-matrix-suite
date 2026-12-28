# Analytic complex Raman derivatives: reuse and qualification

Scope: B3LYP then CAM-B3LYP restricted singlet TDA complex-polarizability
nuclear derivatives, qualified on Oracle against pyridine finite differences.

Reuse inventory (24 December 2026): tools/tool_registry.json identifies
matrix-pyscf as the electronic owner. matrix-engines.remote_qm launches
PySCF jobs; matrix-pyscf.optical_response extracts the response space;
matrix-pyscf.tda_operator provides the full native TDA action;
matrix-trinity.pyscf_iterative_response already solves the damped response
with SciPy GMRES. Its signed-displacement exporter and matrix-link reader
already support complex Raman data. matrix-trinity.raman_derivatives owns
Cartesian ordering and translation checks. matrix-pyscf.hessian uses native
analytic Hessians. matrix-pyscf.lagrange_response treats MC-PDFT and is not
a TDA derivative implementation. The registry, owner packages, engines,
TRINITY workflows and benchmarks contain no analytic damped Raman gradient.

Missing operation: analytic differentiation of the complete complex response,
including orbital relaxation, basis derivatives and range-separated exchange.
Reuse native PySCF TDA quadratic gradients and CPHF nuclear response rather
than inventing an eigensolver. Both frequency branches and the restricted
singlet factor must match the existing polarizability. Off-shell response
vectors require an explicit finite-difference qualification; excited-state
gradient agreement alone does not establish this identity.

Native PySCF TDDFT gradients do not support density-fitted references. The
first implementation must reject DF explicitly, and qualification must use
identical conventional two-electron integrals on both analytic and displaced
sides. Never silently remove DF from an existing reference.

The full-space damped solver is now owned by matrix-pyscf.damped_response.
The former TRINITY import remains a compatibility re-export of that same
implementation, rather than a second response algorithm. The analytic owner
therefore imports only NumPy, SciPy and native PySCF at runtime; it does not
require TRINITY. The wavelength conversion and numerical algorithm are kept
identical. This isolates the prospective PySCF contribution from spectroscopy.

For the moderate pyridine finite-difference control, the existing
`matrix_pyscf.optical_response.restricted_response_data` can assemble the
same complete native TDA operator. The benchmark caches that A as the matvec
for the **unchanged** `PySCFIterativePolarizability` GMRES, with the same native
orbital diagonal, dipoles, frequency branches and residual gates. This is
operator reuse, not an energy-window approximation or a second solver. It is
bounded to 8000 configurations in the molecular benchmark. Large contact
systems continue to use native matrix-free products.

At the common CAM-B3LYP reference the assembled/native tensor difference is
1.87e-14 relative, with zero SCF cycles; saved native response vectors have
assembled-operator relative residuals below 1.94e-10. The full record is
`results/assembled-control.json`. Individual signed-point SCF checkpoints are
reused when changing this matrix representation.
