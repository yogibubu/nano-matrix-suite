> Historical initial qualification. Its numerical limitations are resolved by the completed [GDV/native follow-up](../qmqm_gdv_20261023/README.md).

# Excited-state capped QM/QM′ connection — 2026-10-23

## Implemented scope

LINK's `capped_subtractive` backend now evaluates state-resolved components:

```
E = E_low(real) + E_high(model) - E_low(model)
g = g_low(real) + P.T (g_high(model) - g_low(model))
H = H_low(real) + P.T (H_high(model) - H_low(model)) P
```

`P` is the Cartesian projection of the physical model atoms and affine H link
atoms. The configured `oniom_link_atom_scale` is used both on initialization and
at subsequent evaluations. No second derivative of this constant affine map is
needed. Invalid coefficients, incomplete topology, and an outer electronic root
are rejected: each component specifies its own charge, multiplicity and target
state. Ground and excited components may be combined explicitly.

- Native closed-shell singlet sTDA and explicit open-shell spin-flip sTDA provide
  total energies, analytic gradients and the existing analytic Hessian operator.
  There is no new electronic parametrization, posterior correction or dependency.
- Native APOC uses AO transition densities and actual cross-geometry AO overlaps,
  with both AO self-overlaps as metrics. It selects the root **before** obtaining
  its gradient/Hessian, and rejects insufficient or ambiguous matches.
- The Gaussian/GDV component uses LINK's existing amplitude-manifold APOC policy.
  A changed root triggers a new derivative evaluation for that root, including
  the Hessian when requested. This path has local test-double coverage; the real
  GDV calculation is deferred until Mac Studio is available.
- Each component owns a separate accepted state reference and initial anchor.
  Trial/FD evaluations never advance them. Acceptance validates all components
  before updating any reference. Initial state correspondence across different
  Hamiltonians/model systems must be specified by the caller; equal root numbers
  do not prove equal electronic character.
- The optimizer receives the component state diagnostics and uses the smallest
  reported component gap as a conservative trust control. This quantity is **not**
  an excitation gap or spectrum of the assembled composite Hamiltonian.
- The final-Hessian path now requests the analytic projected three-term Hessian
  when the components support it. Failures of analytic calculations propagate.
  Existing gradient-only GFN-FF combinations retain their numerical-Hessian route.
- In-memory component state payloads are retained in the parent result. Disk
  cache records without those payloads are reevaluated before they can be accepted.

This connection covers single-surface energies and nuclear derivatives. It does
not establish composite interstate couplings, transition intensities, MECI
validation, or automatic matching between levels. The existing native Hessian
restrictions, frozen configuration selection and orbital/root gap guards remain.
The native component uses at least six roots (or the requested larger manifold)
and rejects failed matching rather than silently reverting to energy ordering.

## Configuration

The parent remains `electronic_state=0`; the state belongs to each component.
For example, the high component may be Gaussian/GDV TDA and the two low
components native sTDA. Choose the physical target separately in every component.
`state_spin="spin-flip"` is required for a native open-shell response.
`tda_spectral_range_ev` defaults to 7 eV and controls the native response selection
window; the H2 transport control uses 30 eV to retain its high-energy excitation.
This is a configuration-space choice, not a change in the SCF convergence.

```python
low_real = QMScanBackend(name="matrix_gfn2", electronic_state=1)
low_model = QMScanBackend(name="matrix_gfn2", electronic_state=1)
high_model = QMScanBackend(
    name="gaussian", electronic_state=1, excited_states=6,
    route="#p B3LYP/6-31G(d) TDA=(NStates=6,Root=1) Force",
    executable="/Users/vincenzobarone/bin/matrix-gdv",
)
backend = QMScanBackend(
    name="capped_subtractive",
    oniom_high_atoms=(0, 1, 2),  # example indices; choose the actual active region
    topology_bonds=((0, 1), (1, 2), (2, 3)),
    composite_terms=(
        QMBackendTerm("low_real", +1, low_real),
        QMBackendTerm("high_model", +1, high_model),
        QMBackendTerm("low_model", -1, low_model),
    ),
)
```

This example documents the interface; it is not a completed GDV benchmark.

## Local validation

Command (source paths are installed by `tests/conftest.py`):

```
/Users/vincenzobarone/.venvs/matrix/bin/python -m pytest -q \
  tests/test_matrix_qmqm_excited.py tests/test_matrix_fragment_oniom.py \
  tests/test_link_native_hessian_certification.py
```

Result: **26 passed**. Coverage includes analytic cap transport at a nondefault
scale, root exchange and derivative reevaluation, actual external APOC policy
with synthetic manifolds, rejection of unrelated states/missing Hessians, accepted
versus last-trial references, transactional acceptance, final analytic-Hessian
selection, and component-gap propagation. These unit tests do not replace a real
high-level QM backend calculation.

`validate_native.py` exercises `GeometryEvaluationService.evaluate`,
`accept_electronic_state`, and the optimizer's final analytic-Hessian selector
using real native calculations, all at default SCF settings.

The H2 cut-bond case uses gas-phase native sTDA on the real system and low model,
and native ALPB-water sTDA on the high model. All three terms are excited. It is
a small derivative/transport control, **not** a useful molecular partition or a
validation of the accuracy of a higher-level QM treatment. The correction is
nonzero. The complete Cartesian Hessian includes the link-atom cross blocks.

| Central FD step (bohr) | Energy/gradient error (Ha/bohr) | Hessian action/gradient FD error (Ha/bohr²) | Minimum APOC overlap |
|---|---:|---:|---:|
| 0.0020 | 1.274e-6 | 4.675e-6 | 0.999998760 |
| 0.0010 | 3.182e-7 | 1.169e-6 | 0.999999690 |
| 0.0005 | 7.935e-8 | 2.921e-7 | 0.999999923 |

Both errors decrease by approximately four on halving the step. Raw Hessian
reciprocity error is 9.71e-17 Ha/bohr². All trial calculations leave all accepted
component references unchanged. `native_transport.json`, `.npz` and `.log`
retain the numerical results, input geometry, test direction and Hessian.

A real distorted-formaldehyde triplet-reference SF calculation also exercises
energy, gradient and cross-AO APOC continuation: the displaced root remains root
1, with overlap >0.9999999997. This is a real open-shell connection check, not an
open-shell Hessian accuracy benchmark.

## Explicit unresolved numerical limitation

At default SCF settings the distorted-formaldehyde closed-shell component has
energy-FD/analytic-gradient discrepancies of roughly 1.0e-4 and 1.7e-4 Ha/bohr at
steps 0.002 and 0.001 bohr; they do not show a converged FD sequence. Its analytic
Hessian is rejected by the existing mixed-Fock consistency guard (primal mismatch
about 3.4e-7). These results **do not qualify that larger Hessian**. No guard,
SCF tolerance or geometry convergence setting was changed. The passing H2
transport control must not be generalized to default-setting Hessian availability
for all molecules. The rejection is preserved in the JSON report.

## Deferred work

Per the user's instruction, the real Gaussian/GDV + native excited-state
composite numerical calculation will be performed later on Mac Studio. There is
no claim yet of a completed high-level QM/QM′ geometry, Hessian or PES benchmark.
