# ADR-0035: LOCK rovibrational engine

## Status

Accepted, 2026-10-15.

## Decision

The MATRIX rovibrational tool is named **LOCK**, for **Large-amplitude and
Overall-rotation Coupled Kinetics**. Its public command is `matrix lock`.
`matrix rovib` and the `matrix-rovib` package remain compatibility identifiers.

LOCK owns the overall-rotation Hamiltonian, Watson A/S quartic and sextic
centrifugal distortion, contracted LAM–rotation Hamiltonians, coupled-state
assignments and rotational line lists. The native NumPy/C++ implementation is
the sole production kernel. A historical rotor implementation remains an
internal numerical migration reference loaded only through an explicit API.

WMS-Rot and LOCK are two editions of the same spectroscopy line. WMS-Rot is
the reduced web edition for immediate rigid/semi-rigid rotational work in a
browser. LOCK is the complete installed edition and is the only target for
LAM/DVR, general rovibronic coupling, multiple spins, external fields,
non-Abelian symmetry, global refinement and compiled matrix-free execution.

TRINITY owns the vibrational representation: ESALC scan acquisition, Cartesian
path alignment, molecular metric tensors, DVR grids and the low-dimensional
potential surface. Its hand-off to LOCK is the versioned
`matrix.lock.lam_rotation_surface.v5` NPZ artifact. The artifact contains the
potential, pointwise reduced tensors `F`, `rho` and `R`, and optional dipole and
Watson quartic/sextic surfaces. Named rank-2 spin tensor surfaces support
contraction on the same DVR wavefunctions. LOCK does not reconstruct molecular
geometry or repeat TRINITY's coordinate work. The reader accepts v1 through v3
artifacts for backward compatibility.

The contracted Hamiltonian used by LOCK is

\[
H_J = H_{\mathrm{LAM}} + \sum_a L_a J_a
      + \frac{1}{2}\sum_{ab} Q_{ab}(J_aJ_b+J_bJ_a)
      + \sum_k D_k(q)\,O_k(J),
\]

where the LAM matrices are contracted in the low-energy DVR basis. Torsion,
inversion, puckering and two-coordinate LAM problems share this contract.
ORACLE may also attach the complete permutation--inversion action on the
labelled Cartesian grid. Candidate operations come only from the frozen
isotope-labelled bond graph and are retained only after geometric
certification at every grid point. LOCK constructs the finite-group character
table from the class algebra and therefore does not require the group name or
an Abelian multiplication rule. Multidimensional irreducible representations
are projected as full isotypic blocks, and nuclear-spin orbits are derived from
the same atom permutations.

## Consequences

- Historical rotor text files remain readable through the compatibility API;
  production commands use LOCK names.
- An ESALC 1D or 2D scan attempts to emit `lock_lam_rotation_surface.npz`
  directly, together with a `lock_input.json` provenance hand-off.
- New coupled calculations use `matrix lock lam-rotation` and do not depend on
  mutable globals, data-frame boundaries or browser-oriented code.
- Rigid-rotor production spectra use `matrix lock rotor-spectrum`.
- TRINITY and LOCK can evolve independently across their versioned surface
  boundary while sharing the same DVR coordinate convention.
- Named-group branches are forbidden in the production symmetry path; groups
  such as the methylamine order-12 PI group are regression cases for the same
  geometry-derived finite-group implementation.
