# Spectator-region ground-state geometry delta

The user accepted transfer of the ground-state DFT-minus-XTB geometry correction
to uridine's sugar after inspecting its small participation in both transitions.
The decision is supported by full-molecule compact8 TDA Lowdin populations:

| State | Sugar hole | Sugar electron | Leading NTO pair |
| --- | ---: | ---: | ---: |
| n -> pi* | 0.0804% | 0.7823% | 99.8399% |
| pi -> pi* | 2.3175% | 0.3146% | 95.5107% |

These quantify the native low(real) response at the excited QM/QM minima, rather
than a full-uridine B3LYP calculation. Auxiliary low-level response eigenvalues
are not reported as observable excitation energies.

## Generic implementation

`matrix_link.transfer_internal_geometry_delta` takes the high/low S0 geometries,
a target geometry, moving-atom indices, optional frozen distances and a common frozen coordinate chart.
The supplied Wilson B must differentiate internal values with respect to
Cartesian angstrom. A caller-supplied periodic difference handles dihedrals.

Let U span the left singular space of B's moving-atom columns at high-level S0, restricted to the null space of the frozen-distance Jacobian.
Compute `delta = U.T (s(high_S0)-s(low_S0))`. Backtransform the target satisfying
`U.T (s(corrected)-s(target)) = delta`, varying only the moving atoms.
The other atoms remain bitwise fixed. Nonlinear frozen-distance constraints retain their original target lengths; they are excluded from the transferable correction. This is a generic geometry-transfer API;
no molecular optimizer, response equation or convergence threshold is modified.

## Uridine application

- High reference: existing Oracle `/home/enzo/uridine/urid.fchk`,
  B3LYP-D3BJ/6-31+G(d). Its basis/dispersion differ from the capped B3LYP/6-31G*
  excited chromophore model and must be named explicitly.
- Low reference: native GFN2 S0 optimization from that conformation through the
  KeyMaker `optimization.minimum.v1` gateway, standard LINK defaults.
- Native S0 converged in 19 accepted steps; max gradient 7.07e-5 hartree/bohr.
- Moving region: 18 sugar atoms. Fixed region: 11 physical uracil atoms.
- All three backtransformations converged in 17 iterations, residual <3.5e-12.
- RMS sugar shift: S0 0.43984 A; n-pi* 0.44128 A; pi-pi* 0.42753 A.
- Fixed-region displacement exactly zero in every state.
- The glycosidic N-C stretch is not corrected: its three state-specific lengths remain 1.464878, 1.467484 and 1.467708 A, largest numerical change 3.1e-13 A.
- Use the definitive `boundary_preserved` outputs; the earlier unconstrained transfer is superseded.

Corrected structures are saved separately. The geometry operation does not
produce corrected energies, gradients, force constants or new stationary-point
certificates. The existing derivative-qualified QM/QM fields retain their own
source geometries and provenance.
