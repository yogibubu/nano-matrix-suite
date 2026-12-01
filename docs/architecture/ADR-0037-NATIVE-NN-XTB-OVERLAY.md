# ADR-0037: Native NN-xTB overlay for MATRIX-GFN2

## Status

Accepted — molecular analytic gradient and Hessian implemented. The provisional `gfn2-rs` v0.6.1 model is
the agreed scientific reference for this port; this does not imply equivalence
to any unreleased authors' weights.

## Decision

MATRIX supports two explicit modes:

* `MATRIX-GFN2`: the existing native Hamiltonian, with no neural correction;
* `MATRIX-NN-XTB`: the same native Hamiltonian plus the NN-xTB Hamiltonian
  parameter overlay, evaluated inside `matrix-gfn2`.

The second mode must never call TBLite or an external xTB executable and must
never silently fall back to plain GFN2. The current public route is enabled
for dense molecular calculations using analytic first and second derivatives,
including the complete NN parameter chain and stationary CPSCF response.
Unsupported symmetry, embedding and orbital-retention modes fail explicitly.
The current Hessian requires integer final orbital occupations. Routine
large-system performance remains a separate release gate.

## Equivalence gate

The NN mode becomes high-throughput production-enabled only after all six gates pass:

1. `.gfn2nn` binary reader and tensor checksum parity;
2. E(3)-equivariant MACE encoder parity on fixed geometries;
3. atom, shell, and global Hamiltonian-head mapping parity;
4. energy, gradient, and Hessian-vector derivative parity;
5. calculator/CLI selection with plain mode regression unchanged;
6. validation on water, ethane, and tiopronin, including geometry and
   finite-difference checks.

The current code implements the model boundary, selection contract, all
fixed-geometry MACE layers, all 33 heads, physical denormalization, and neural
coordinate VJP/HVP for the provisional three-layer model. Rotation,
translation and atom-permutation behavior passes. Direct reference parity on
water, ethane and tiopronin is better than `5e-16` for descriptors and
`9e-17` for bounded heads. The water reference is an automated optional gate.

The implemented analytic force uses

`dE/dR = (dE/dR)_fixed_p + sum_p (dE/dp) (d Delta_p/dR)`.

Both factors are implemented. The network predicts distinct shell and atom
parameters for every atom at every geometry. The calculator carries these
through its per-atom basis and shell-partition inputs; H0, coordination
and repulsion kernels (including fixed-parameter coordinate derivatives) also
accept different parameters for two atoms of the same element. These paths
have finite-difference tests. A dedicated conversion maps the provisional
reference's raw xTB head units (for example GAM3, KCN, POLY and level energies)
to MATRIX's stored parameter units. The complete geometry-dependent parameter
state now applies every head, including physical floors and masks for absent
shell couplings. Its 74 water values (atom, shell and global) match the
provisional reference within `2e-12`. The D3 coordination-radius convention
and xTB's historical bohr conversion are handled explicitly. H0, repulsion
and the dense Klopman-Ohno SCC kernel now accept the corresponding learned
global coefficients; their fixed-parameter energy/gradient/Hessian-vector
derivatives pass finite-difference tests. The state also constructs D4 and
CN-dependent AES parameter objects with the shifted damping constants and
per-atom multipole radii; these are wired into the unfused development SCF path.

The development energy route carries the atom/shell/global state through H0,
SCC, AES, D4 pair, charge-dependent ATM and repulsion. Energy differences from
the provisional reference are `4.1e-12 Eh` (water), `4.3e-12 Eh` (ethane) and
`2.3e-10 Eh` (tiopronin). Numerical derivatives of the full energy pass the
provisional water gradient (`<1e-7 Eh/bohr`) and Hessian (`<1e-6 Eh/bohr²`)
gates. The public NN calculator now reuses this dense route for energies,
charges and bond orders. The public gradient now combines the analytic
fixed-parameter MATRIX force with the analytic NN coordinate VJP. Its
head-energy adjoints are analytic stationary-SCC contractions for all active
molecular heads (including basis exponent, CAMM, D4/ATM and Pulay terms);
an explicit coordinate-difference audit remains available. Hessians and
frequencies now use the complete analytic NN Hessian. The water frequencies
with standard masses pass the provisional reference gate at `0.03 cm^-1`.
An independent 19-atom tiopronin check found differences of `3.24e-11 Eh`
in energy and `3.48e-9 Eh/bohr` in the maximum Cartesian gradient component
against the provisional Rust evaluator using the coordinate-difference audit.
The parameter-response gradient agrees with an independent coordinate
difference on tiopronin within `1.85e-8 Eh/bohr`.
`evaluate_nn_hessian_analytic(...)` assembles analytic `E_RR`,
`E_Rp p_R + p_R^T E_pR`, `p_R^T E_pp p_R`, and `E_p p_RR` using the existing
GFN2 Hessian, head adjoints, CPSCF and neural derivatives. This includes H0,
SCC, AES, D4 pair/ATM, repulsion, moving exponents and all `atom.rcov` CN
cross terms. `evaluate_nn_hessian_mixed_response(...)` is a compatibility
entry point to this analytic assembly. Directional SCF probes are available
only through the explicitly named `evaluate_nn_hessian_mixed_response_audit`.
The full-matrix and head-response validations are recorded in
`docs/reports/NN_XTB_ANALYTIC_RESPONSE_COMPARISON_20261011.md` and
`tests/test_matrix_gfn2_nn_analytic_hessian.py`. These derivative checks do
not establish large-system throughput.
Averaging parameters over equivalent
elements would define a different model.

For the validation water geometry, the provisional reference gives NN energy
`-4.8381177597326381 Eh`, the nine Cartesian gradient components in
`tests/fixtures/nn_xtb_water_energy_gradient.json`, and its analytic Hessian
in `tests/fixtures/nn_xtb_water_hessian.tsv`. Plain MATRIX-GFN2 gives
`-5.070195806346191 Eh` against provisional plain GFN2
`-5.0701958037796917 Eh`. The NN Hessian fixture passes through both the
analytic assembly and the independent full-energy difference audit.

The provisional model and Rust source are a reproducible reference for this
port; equivalence to the authors' published NN-xTB model requires their
released weights and implementation. Large-system performance qualification
remains separate from the completed molecular derivative implementation.
