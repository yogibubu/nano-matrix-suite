# Complete-space damped electronic response

The response implementation retains the full PySCF electronic operator and its
native 1e-9 relative residual criterion. It reuses original unshifted vector/action
pairs across all three electric-field directions and both frequency branches,
with a laser-targeted block-BFGS preconditioner, SciPy GCROT and original-residual
GMRES polishing. Completed components and unfinished iterates have separate
checkpoint acceptance rules. No SCF restart or physical parameter change is needed.

Exact compiled density-fitting exchange, reusable contraction buffers, native AO
integral checkpoints and equivalent molecular-orbital GGA contractions reduce
repeated preparation and action costs. A reference/candidate/reference measurement
selects the contraction only after a 1e-10 agreement check, requiring a 1.05 speed
ratio. A compatible saved selection avoids recalibration after restart.

## Fixed-field Ag qualification

Pyridine--Ag20, band 12 minus: 150443 excitations, CAM-B3LYP, jun-cc-pVTZ on
C/N/H and def2-SVP/ECP on Ag, 514.5 nm, damping 0.0037 hartree. All six response
equations pass the native residual criterion; maximum residual is
1.7433851429185269e-10. A fresh process rechecks all six solutions with the final
operator without resolving them; its largest residual is 1.7433833541369977e-10.

On an AMD EPYC 7543 Linux system with twelve allocated threads, a complete
complex-vector action takes 188.2868 s with native PySCF and 43.4239 s with the
qualified implementation (4.3360 times faster). Relative action error is
1.6222252758212003e-14. This is an operator timing, not a six-equation or Raman
calculation speedup. The checked GGA choice retains the native contraction:
41.6015 s for the MO candidate versus 41.2964--42.7692 s for native controls.

Fresh-process preparation takes 87.7670 s using persistent native integrals and
the compatible selection. The control explicitly forbids integral rebuilding
and selection recalibration. All eight qualified source hashes and hardware
metadata accompany the numerical results.

## Verification and remaining production work

123 focused local tests and 21 compute-host tests pass. Tests cover original
operator reuse, shifted preconditioning, checkpoint identity, cached contractions,
automatic selection and native integral restoration. Ag qualification concerns
one displaced geometry, not completed four-band contact intensities. Au resumes
from its preserved native TDA search and 27 saved original operator pairs.

The matched six-equation total-time control waits for the Au result and compares
the earlier and optimized solvers from identical saved inputs, with the same
thread budget and final native checks. No total-time acceleration is claimed
before that comparison completes. Raw result files distinguish operator timing,
preparation, component solves and residual rechecks.
