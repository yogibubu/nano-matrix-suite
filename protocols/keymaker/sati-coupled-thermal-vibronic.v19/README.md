# Exact shared optical span for independent-reference completion

This approved continuation of v18 retains the same AS/AH Hamiltonian, 300 K
thermal model, FC/HT fields, electronic energies, auxiliary state and numerical
thresholds. It addresses optical-source truncation without increasing the
declared resource limits or rescaling intensity.

Complete the union of the independent and response-subtracted optical banks
in each electronic block. Their projected Gaussian vectors share a small
residual Gram matrix. Its resolved eigenvectors define explicit orthogonal
source-completion functions; both independent and coupled calculations use
exactly this same completed space. Only machine-level linear dependencies
are removed, with their floor recorded.

Hamiltonian matrix elements include the full exterior action on each source.
The operator acting on a linear Gaussian has the form `(c+h.z)Q(z)G(z)` plus
a linear correction, with Q quadratic. The existing normal-order algebra
gives exact common-reference moments. Compiled Gaussian recurrences project
the complete action into the independent-state functions; no cubic tensor or
large exterior-state list is required.

The primary electronic coupling blocks retain the exact conserved auxiliary
sectors. At most six residual functions per electronic state complete the
joint optical span; these are handled by the established stationary thermal
quadrature. The original memory limit and all quadrature, optical-strength,
correction-convergence and negativity checks remain mandatory.

Verification covers direct Gaussian quadrature, exterior-action agreement
against a larger Fock basis, exact thermal optical moments, identical union
bases in both controls, original-owner profile agreement, checkpoint reuse
and execution through KeyMaker. A successful tool test does not certify
molecular basis convergence. All previous results and checkpoints remain
available under their original identities.
