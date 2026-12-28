# Auxiliary TDA root-sign diagnostic

The three targeted low singlet roots are an auxiliary diagnostic. They do not
supply a truncated sum over states to the Raman calculation: the latter solves
the complete native (A +/- z) response equations independently at relative
residual 1e-9. Root eigenvectors and energies may be reused by an optional
spectral preconditioner; they do not replace the physical operator or define
a truncated state sum. Their auxiliary tolerance does not set the acceptance
tolerance of the linear solve.

The auxiliary default residual tolerance is now 1e-3 hartree. Acceptance also
requires E_i > 10 r_i, using either explicitly saved native residual norms or
the conservative bound supplied by native convergence flags. Negative roots
are retained and rejected. For near-zero positive estimates with an unresolved
sign margin, the native diagnostic tightens adaptively and reuses the computed
vectors. This diagnoses the targeted Ritz estimates; it does not certify
positive definiteness of the entire excitation space.

Strictly qualified cached roots remain reusable. The response matrix,
functional, basis, geometry, damping, SCF thresholds, displacement step and
Raman residual acceptance are unchanged.

For the six in-progress Ag/Au contact points, actual native Ritz vectors and
A*v products were checkpointed, with the original orbitals independently
identified by their byte fingerprints. All six pass the auxiliary criterion:
maximum residual 6.87e-4 hartree, smallest E_i - 10 r_i margin 1.8201 eV.
The stricter auxiliary processes were retired after the corresponding full
response stages confirmed reuse of their qualified SCFs and root records.
No SCF was repeated. The saved records distinguish a qualified Ritz snapshot
from a completed native eigensolver invocation.

Nine targeted unit tests pass, including negative roots, unresolved near-zero
signs, reuse of stricter residual bounds, unchanged native thresholds outside
the auxiliary caller, and unchanged two-branch damped-response identities.
The numerical molecular intensities remain under calculation.
