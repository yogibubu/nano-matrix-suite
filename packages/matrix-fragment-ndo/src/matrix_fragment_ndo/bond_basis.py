"""Bond-local two-orbital populations and charge-adaptive contractions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import FragmentNDOError


def gfn2_bond_basis_parameters(
    atomic_number: int,
    shell: str,
    charge_response: tuple[float, ...],
) -> "BondBasisParameters":
    """Build a bond-end basis from the published GFN2 shell definition.

    GFN2's STO-nG primitive exponents and contraction are the zero-charge
    reference. ``charge_response`` is an explicit, separately fitted small
    correction; this function does not invent or fit its values.
    """
    from matrix_gfn2.parameters import load_gfn2_parameters
    from matrix_gfn2.sto import shell_quantum_numbers, slater_to_gaussians

    try:
        element = load_gfn2_parameters().elements[int(atomic_number)]
    except (KeyError, ValueError) as exc:
        raise FragmentNDOError(f"GFN2 has no parameters for atomic number {atomic_number}") from exc
    shell_parameters = next((item for item in element.shells if item.label == shell), None)
    if shell_parameters is None:
        raise FragmentNDOError(f"GFN2 shell {shell!r} is unavailable for {element.symbol}")
    principal, angular = shell_quantum_numbers(shell)
    primitives = slater_to_gaussians(
        shell_parameters.gaussian_count, principal, angular,
        shell_parameters.slater_exponent,
    )
    # The primitive metric follows the same normalized Gaussian convention as
    # MATRIX-GFN2's integral kernels.
    from matrix_gfn2.basis import ContractedGaussian, contracted_overlap

    primitive_functions = tuple(
        ContractedGaussian(
            center_bohr=(0.0, 0.0, 0.0), angular=(angular, 0, 0),
            primitives=(primitive,), atom_index=0, shell=shell,
            slater_exponent=shell_parameters.slater_exponent,
        )
        for primitive in primitives
    )
    metric = tuple(
        tuple(contracted_overlap(left, right) for right in primitive_functions)
        for left in primitive_functions
    )
    return BondBasisParameters(
        element=element.symbol,
        shell=shell,
        primitive_exponents=tuple(item.exponent for item in primitives),
        base_coefficients=tuple(item.coefficient for item in primitives),
        charge_response=tuple(charge_response),
        primitive_overlap=metric,
    )


@dataclass(frozen=True)
class AdaptedBondOrbital:
    """A contracted GFN2-derived orbital and coefficient response to charge."""

    gaussian: object
    primitive_coefficient_derivative: np.ndarray


def build_adapted_bond_orbital(
    parameters: "BondBasisParameters",
    center_bohr: tuple[float, float, float],
    atom_index: int,
    bond_charge: float,
) -> AdaptedBondOrbital:
    """Materialize a charge-adapted contracted Gaussian at one bond end."""
    from matrix_gfn2.basis import ContractedGaussian, GaussianPrimitive
    from matrix_gfn2.sto import shell_quantum_numbers

    adapted = adapt_bond_contraction(parameters, bond_charge)
    _, angular = shell_quantum_numbers(parameters.shell)
    gaussian = ContractedGaussian(
        center_bohr=center_bohr,
        angular=(angular, 0, 0),
        primitives=tuple(
            GaussianPrimitive(exponent, coefficient)
            for exponent, coefficient in zip(
                parameters.primitive_exponents, adapted.coefficients, strict=True
            )
        ),
        atom_index=int(atom_index),
        shell=parameters.shell,
        slater_exponent=1.0,
    )
    return AdaptedBondOrbital(gaussian, adapted.derivative_wrt_bond_charge)


@dataclass(frozen=True)
class BondBlockSolution:
    """Closed-form generalized eigenpairs and two-center Mulliken charges."""

    eigenvalues_hartree: np.ndarray
    eigenvectors: np.ndarray
    mulliken_populations: np.ndarray
    bond_charges: np.ndarray


@dataclass(frozen=True)
class OrbitalPairBondSolution:
    ao_indices: tuple[int, int]
    solution: BondBlockSolution


@dataclass(frozen=True)
class BondBasisParameters:
    """One element/shell contraction parametrization for a single bond end.

    The primitive exponents remain fixed in this first prototype. A bond's
    local charge changes its contraction coefficients, mirroring the adaptive
    contraction strategy of q-vSZP while assigning a separate descriptor to
    each bond endpoint.
    """

    element: str
    shell: str
    primitive_exponents: tuple[float, ...]
    base_coefficients: tuple[float, ...]
    charge_response: tuple[float, ...]
    primitive_overlap: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        exponents = np.asarray(self.primitive_exponents, dtype=float)
        coefficients = np.asarray(self.base_coefficients, dtype=float)
        response = np.asarray(self.charge_response, dtype=float)
        overlap = np.asarray(self.primitive_overlap, dtype=float)
        count = exponents.size
        if not self.element or not self.shell or count < 1:
            raise FragmentNDOError("bond basis requires an element, shell, and primitive")
        if coefficients.shape != (count,) or response.shape != (count,):
            raise FragmentNDOError("basis coefficients and charge response must match primitive count")
        if overlap.shape != (count, count) or not np.allclose(overlap, overlap.T, atol=1e-12):
            raise FragmentNDOError("primitive overlap must be a symmetric square matrix")
        if not np.all(np.isfinite(exponents)) or np.any(exponents <= 0.0):
            raise FragmentNDOError("primitive exponents must be positive and finite")
        if not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(response)):
            raise FragmentNDOError("basis contractions and charge responses must be finite")
        if not np.all(np.isfinite(overlap)) or np.linalg.eigvalsh(overlap)[0] <= 0.0:
            raise FragmentNDOError("primitive overlap must be positive definite")


@dataclass(frozen=True)
class AdaptedBondContraction:
    coefficients: np.ndarray
    derivative_wrt_bond_charge: np.ndarray


def solve_bond_block(
    energy_a_hartree: float,
    energy_b_hartree: float,
    coupling_hartree: float,
    overlap_ab: float,
    *,
    occupancy: int = 2,
) -> BondBlockSolution:
    """Solve a real 2x2 generalized bond eigenproblem in closed form.

    The overlap is retained within the bond block. The resulting occupied
    orbital defines endpoint Mulliken populations and bond-local charges
    ``q_A=1-n_A`` and ``q_B=1-n_B`` for a two-electron bond.
    """
    a, b, coupling, overlap = map(
        float, (energy_a_hartree, energy_b_hartree, coupling_hartree, overlap_ab)
    )
    if not np.all(np.isfinite((a, b, coupling, overlap))):
        raise FragmentNDOError("bond-block elements must be finite")
    if abs(overlap) >= 1.0:
        raise FragmentNDOError("two-center overlap must satisfy |S_AB| < 1")
    if not isinstance(occupancy, (int, np.integer)):
        raise FragmentNDOError("bond-block occupancy must be an integer")
    if occupancy not in (0, 2):
        raise FragmentNDOError("the initial bond block supports only 0 or 2 electrons")
    s2 = overlap * overlap
    quadratic = 1.0 - s2
    linear = 2.0 * coupling * overlap - a - b
    constant = a * b - coupling * coupling
    discriminant = linear * linear - 4.0 * quadratic * constant
    if discriminant < -1e-12:
        raise FragmentNDOError("bond generalized eigenproblem has a negative discriminant")
    root = float(np.sqrt(max(discriminant, 0.0)))
    values = np.asarray(((-linear - root) / (2.0 * quadratic),
                         (-linear + root) / (2.0 * quadratic)))
    if root <= 1e-13:
        vectors = np.column_stack(
            (np.asarray((1.0, 0.0)), np.asarray((-overlap, 1.0)) / np.sqrt(1.0 - s2))
        )
    else:
        columns = []
        hamiltonian = np.asarray(((a, coupling), (coupling, b)))
        metric = np.asarray(((1.0, overlap), (overlap, 1.0)))
        for value in values:
            vector = np.asarray((coupling - value * overlap, value - a))
            if np.linalg.norm(vector) <= 1e-13:
                vector = np.asarray((value - b, value * overlap - coupling))
            norm2 = float(vector @ metric @ vector)
            if norm2 <= 0.0 or not np.isfinite(norm2):
                raise FragmentNDOError("could not normalize bond-block eigenvector")
            columns.append(vector / np.sqrt(norm2))
        vectors = np.column_stack(columns)
        residual = hamiltonian @ vectors - metric @ (vectors * values)
        if np.linalg.norm(residual) > 1e-9:
            raise FragmentNDOError("analytic bond-block eigenvectors failed their residual check")
        if not np.allclose(vectors.T @ metric @ vectors, np.eye(2), atol=1e-10):
            raise FragmentNDOError("analytic bond-block eigenvectors are not overlap-orthonormal")
    metric = np.asarray(((1.0, overlap), (overlap, 1.0)))
    if occupancy == 2:
        populations = 2.0 * vectors[:, 0] * (metric @ vectors[:, 0])
        charges = 1.0 - populations
    else:
        populations = np.zeros(2)
        charges = np.zeros(2)
    return BondBlockSolution(values, vectors, populations, charges)


def solve_bond_from_orbital_state(
    orbital_state: object,
    atom_a: int,
    shell_a: str,
    atom_b: int,
    shell_b: str,
) -> OrbitalPairBondSolution:
    """Extract the strongest requested AO pair from a shared xTB orbital state.

    The converged GFN2 Fock and overlap matrices are used only to seed and
    inspect the bond-local block; the resulting fragment-NDO model is a
    separately parameterized Hamiltonian.
    """
    try:
        ao_atom = np.asarray(orbital_state.ao_atom, dtype=int)
        ao_shell = tuple(str(shell) for shell in orbital_state.ao_shell)
        fock = np.asarray(orbital_state.fock, dtype=float)
        overlap = np.asarray(orbital_state.overlap, dtype=float)
    except (AttributeError, TypeError, ValueError) as exc:
        raise FragmentNDOError("orbital state lacks AO labels, Fock, or overlap data") from exc
    if fock.ndim != 2 or fock.shape[0] != fock.shape[1] or overlap.shape != fock.shape:
        raise FragmentNDOError("orbital-state Fock and overlap matrices must be square and conformable")
    if ao_atom.shape != (fock.shape[0],) or len(ao_shell) != fock.shape[0]:
        raise FragmentNDOError("orbital-state AO labels do not match matrix dimensions")
    if int(atom_a) == int(atom_b):
        raise FragmentNDOError("bond endpoints must be distinct atoms")
    indices_a = np.flatnonzero((ao_atom == int(atom_a)) & (np.asarray(ao_shell) == str(shell_a)))
    indices_b = np.flatnonzero((ao_atom == int(atom_b)) & (np.asarray(ao_shell) == str(shell_b)))
    if not len(indices_a) or not len(indices_b):
        raise FragmentNDOError("requested atom/shell pair is absent from the orbital state")
    pair = max(
        ((int(i), int(j)) for i in indices_a for j in indices_b),
        key=lambda indices: abs(float(fock[indices[0], indices[1]])),
    )
    i, j = pair
    solution = solve_bond_block(
        fock[i, i], fock[j, j], fock[i, j], overlap[i, j], occupancy=2
    )
    return OrbitalPairBondSolution(pair, solution)


def adapt_bond_contraction(
    parameters: BondBasisParameters,
    bond_charge: float,
) -> AdaptedBondContraction:
    """Build a normalized contraction and its analytic charge derivative."""
    charge = float(bond_charge)
    if not np.isfinite(charge):
        raise FragmentNDOError("bond charge must be finite")
    base = np.asarray(parameters.base_coefficients, dtype=float)
    response = np.asarray(parameters.charge_response, dtype=float)
    overlap = np.asarray(parameters.primitive_overlap, dtype=float)
    unnormalized = base + charge * response
    norm2 = float(unnormalized @ overlap @ unnormalized)
    if norm2 <= 1e-20 or not np.isfinite(norm2):
        raise FragmentNDOError("charge-adapted contraction has zero or invalid norm")
    norm = np.sqrt(norm2)
    coefficients = unnormalized / norm
    derivative = response / norm - coefficients * (coefficients @ overlap @ response) / norm
    return AdaptedBondContraction(coefficients, derivative)
