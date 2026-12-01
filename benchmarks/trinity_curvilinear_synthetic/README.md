# Independent curvilinear oscillator-matrix check

Run from the nano-MATRIX repository root:

```sh
python3 benchmarks/trinity_curvilinear_synthetic/compare.py
```

The script fixes NumPy random seed 7102 and constructs a two-mode polynomial
Hamiltonian and dipole with nonzero cubic and quartic potential tensors,
first and second metric derivatives, and first through third dipole
derivatives. The harmonic frequencies are 970 and 1430 cm⁻¹. It builds
independent dense coordinate and momentum matrices in a direct-product
harmonic-oscillator basis, using the kinetic ordering `p_i q_k p_j` and
`p_i q_k q_l p_j`. Each mode has 12 basis functions. It then compares
exact eigenvalue differences and phase-aligned transition moments with
TRINITY GVPT2, and extrapolates the exact two-mode anharmonicity matrix
coefficients to zero perturbation strength.

The perturbation convention is `H(λ)=H0+λH1+λ²H2` and
`μ(λ)=D1 q+λ D2 q²/2+λ² D3 q³/6`. The exact-vs-second-order errors
for fundamental energies and moments decrease as λ⁴; the overtone
moment error decreases as λ³. Global oscillator parity removes the
nominal λ³ term in the former two observables. This is stronger than
the generic second-order O(λ³) remainder, not a change of method.

The JSON output `comparison.json` contains the tensors' fixed seed,
statewise errors, convergence exponents, and the independent algebraic
`x` check. The 10-to-12-basis change in the largest exact transition
energy is 5.4×10⁻⁶ cm⁻¹. The check validates algebraic and operator
coefficients on this constructed Hamiltonian; it does not validate
electronic derivative acquisition, the physical Eckart metric, or
truncation error on a molecular surface.
