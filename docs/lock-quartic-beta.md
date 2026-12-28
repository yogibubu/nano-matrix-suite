# Principal algebraic quartic beta coefficients

The scientific owner is `matrix_rovib.quartic_beta`. `quartic_vibrational_betas`
defaults to `method="algebraic"`: literal principal Watson energy-order-four
molecular sums in the complete supplied cubic/quartic fields, harmonic
frequencies, Coriolis constants and physical inverse-inertia derivatives.
It returns all five constants in A/Ir or S/Ir and the adiabatic, mixed and
rotational contributions. No oscillator basis, state subtraction, fitted
constant, higher perturbative grade or full metric Taylor bank is used.
All energies and raw dimensionless-q force derivatives are in cm^-1;
q=(a+a†)/sqrt(2). Packed forces are accepted in colexicographic symmetric
order (last index varies slowest), avoiding an additional full quartic bank.
No supplied four-distinct quartic is removed or replaced.

## Usage

```python
from matrix_rovib import (
    quartic_beta_primitives_from_normal_field, quartic_vibrational_betas,
)
p = quartic_beta_primitives_from_normal_field(
    xyz_angstrom, masses_amu, modes_mw, frequencies_cm, f3_cm, f4_cm,
)
beta = quartic_vibrational_betas(p, reduction="S")
excited_parameters = beta.apply_to_lock(ground_parameters, occupations)
# Feed excited_parameters to LOCK's existing rotational Hamiltonian/spectrum.
```

The mass-weighted modes have shape (mode,atom,Cartesian); force tensors must
already use these exact modes and phases. `ground_parameters` is the existing
LOCK `NativeRotorParameters`, with ground-state quartic constants, matching
reduction and Ir representation. The helper updates only the quartics using
D(v)=D(0)-sum beta_i v_i. Rotational constants and their alpha correction,
sextic/octic constants and spin interactions are supplied through the existing
LOCK workflow. No equilibrium constant is silently treated as a ground value.

## Independent controls, preserved

- `quartic_vibrational_betas(p, method="reference")` is the independent
  principal canonical contact using exactly the same physical primitives and
  perturbative order. It retains an explicit workspace budget.
- `centrifugal_response_from_normal_operators` and
  `centrifugal_coefficients_from_ladders` are unchanged. The former is also
  explicitly exposed as `centrifugal_response_reference_from_normal_operators`.
  These general arbitrary-state/oscillator controls are not silently identified
  with the principal beta sums: their state space, grades, reduction and contact
  convention must agree before comparing coefficients.

`linear_quartic_vibrational_betas` evaluates the direct linear beta_D sums,
including degenerate bend centroids. A bending occupation counts the physical
mode once, rather than counting both Cartesian components twice.
Symmetric rotors and degenerate fundamentals require
`principal_coupled_quartic_blocks`, which preserves all within-manifold H21,
H22, H23 and H24 coefficient matrices, including Coriolis/l interactions.
Five asymmetric constants are deliberately not assigned at a symmetric limit.
The returned angular products are Weyl symmetrized when forming a rotational
operator; the polynomial coefficients are not ordered angular words.

## Native build

The LOCK installation builds the C++17 extension once. The extension
computes the molecular beta sums from the normal force field and their
Watson A or S coefficients in `Ir`, `IIr`, or `IIIr`. The quartic, sextic
and octic molecular sums and the rational angular weights are evaluated
in Python. The Herman–Wallis amplitude and H31 formulas also run in
Python. A field producer supplies geometry, masses, modes, and force
derivatives. Herman–Wallis amplitudes also require the dipole derivatives.

## Verification

Remote checks on Apple M3 Ultra with macOS 27.0.1 passed all 20 new and
retained response tests, both from staged sources and from an installed wheel.
The five A/Ir and S/Ir beta constants reproduce the existing development
rotlib checkpoints for H2CO (complete CCSDT(Q)/CBS field), SO2 and the nu9/nu12
trifluoroethylene targets. The same results agree with the independent
principal canonical contact to less than 1e-9 kHz in these cases. HCN linear
coefficients and all CH3F degenerate coefficient blocks also reproduce the
retained native checkpoints. Mode permutation/phase checks and the LOCK
quartic-state shift passed, without modifying supplied force fields.

These are implementation equivalence checks, not new electronic calculations
or claims of experimental accuracy. The unchanged general response tests
remain the regression control. See `quartic-beta-validation.json` for measured
residuals, source fingerprints and the remote reproducibility artifacts.
