from __future__ import annotations

import platform
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import pytest

from matrix_numerics import resolve_native_backend
from matrix_zaff import native_zaff_backend, native_zaff_build_info
from matrix_zaff.bonded import GFNFFDynamicGaussianBondModel, GaussianBondPotential
from matrix_zaff.native_kernels import (
    direct_gaussian_hessian,
    dynamic_gaussian_bond_energy_gradient,
    dynamic_gaussian_bond_hessian_vector,
    gaussian_bond_energy_gradient,
    gaussian_bond_hessian_vector,
    switched_lj_energy_gradient,
)
from matrix_zaff.nonbonded import (
    PersistentGaussianElectrostaticOperator,
    electrostatic_energy_gradient,
    electrostatic_hessian_vector_product,
)


def _system(count: int = 48) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260726)
    coordinates = rng.uniform(-12.0, 12.0, size=(count, 3))
    charges = rng.normal(0.0, 0.35, size=count)
    charges -= np.mean(charges)
    numbers = rng.choice(np.asarray((1, 6, 7, 8)), size=count)
    direction = rng.normal(0.0, 0.1, size=(count, 3))
    return coordinates, charges, numbers, direction


def _require_native() -> None:
    if not native_zaff_build_info()["available"]:
        pytest.skip("optional ZAFF native extension was not built")


def test_native_policy_is_fail_safe_and_strict(monkeypatch):
    fallback = resolve_native_backend(
        extension_available=False,
        extension_name="missing.test.extension",
        workload_size=1000,
        requested="compiled",
    )
    assert fallback.name == "python"
    assert not fallback.accelerated

    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND_STRICT", "1")
    with pytest.raises(RuntimeError, match="missing.test.extension"):
        resolve_native_backend(
            extension_available=False,
            extension_name="missing.test.extension",
            workload_size=1000,
            requested="compiled",
        )


def test_native_build_reports_real_host_architecture():
    _require_native()
    info = native_zaff_build_info()
    assert info["implementation"] == "cpp"
    assert info["precision"] == "float64"
    assert info["openmp"] is False
    expected = (
        {"arm64", "aarch64"}
        if platform.machine() in {"arm64", "aarch64"}
        else {"x86_64"}
    )
    assert info["architecture"] in expected


def test_native_direct_gaussian_energy_gradient_matches_python(monkeypatch):
    _require_native()
    coordinates, charges, numbers, _direction = _system()
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference = electrostatic_energy_gradient(
        coordinates,
        charges,
        atomic_numbers=numbers,
        backend="direct",
    )
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    accelerated = electrostatic_energy_gradient(
        coordinates,
        charges,
        atomic_numbers=numbers,
        backend="direct",
    )
    assert "NATIVE" in accelerated.backend
    assert accelerated.pair_correction_count == reference.pair_correction_count
    assert accelerated.energy_hartree == pytest.approx(
        reference.energy_hartree, abs=2.0e-13
    )
    np.testing.assert_allclose(
        accelerated.gradient_hartree_per_bohr,
        reference.gradient_hartree_per_bohr,
        atol=2.0e-13,
        rtol=2.0e-13,
    )


def test_native_direct_gaussian_hessian_vector_matches_python(monkeypatch):
    _require_native()
    coordinates, charges, numbers, direction = _system()
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference = electrostatic_hessian_vector_product(
        coordinates,
        charges,
        direction,
        atomic_numbers=numbers,
        backend="direct",
    )
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    accelerated = electrostatic_hessian_vector_product(
        coordinates,
        charges,
        direction,
        atomic_numbers=numbers,
        backend="direct",
    )
    np.testing.assert_allclose(
        accelerated,
        reference,
        atol=2.0e-13,
        rtol=2.0e-13,
    )


def test_native_materialized_hessian_is_symmetric_and_matches_python(monkeypatch):
    _require_native()
    coordinates, charges, numbers, _direction = _system(8)
    basis = np.eye(3 * len(charges))

    def materialize(backend: str) -> np.ndarray:
        monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", backend)
        return np.column_stack(
            [
                electrostatic_hessian_vector_product(
                    coordinates,
                    charges,
                    column,
                    atomic_numbers=numbers,
                    backend="direct",
                )
                for column in basis
            ]
        )

    reference = materialize("python")
    accelerated = materialize("compiled")
    operator = PersistentGaussianElectrostaticOperator(
        charges, numbers, backend="direct"
    )
    dense = direct_gaussian_hessian(
        coordinates, operator.charges, operator.widths_bohr
    )
    np.testing.assert_allclose(accelerated, reference, atol=2.0e-13, rtol=2.0e-13)
    np.testing.assert_allclose(dense, reference, atol=2.0e-13, rtol=2.0e-13)
    np.testing.assert_allclose(
        accelerated,
        accelerated.T,
        atol=2.0e-14,
        rtol=2.0e-14,
    )


def test_native_kernel_releases_gil_and_is_concurrently_reproducible(monkeypatch):
    _require_native()
    coordinates, charges, numbers, _direction = _system(96)
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")

    def evaluate(shift: float) -> tuple[float, np.ndarray]:
        result = electrostatic_energy_gradient(
            coordinates + shift,
            charges,
            atomic_numbers=numbers,
            backend="direct",
        )
        return result.energy_hartree, result.gradient_hartree_per_bohr

    serial = [evaluate(shift) for shift in (0.0, 0.01, -0.02, 0.03)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        parallel = list(executor.map(evaluate, (0.0, 0.01, -0.02, 0.03)))
    for (serial_energy, serial_gradient), (parallel_energy, parallel_gradient) in zip(
        serial, parallel, strict=True
    ):
        assert parallel_energy == serial_energy
        np.testing.assert_array_equal(parallel_gradient, serial_gradient)


def test_native_switched_lj_matches_reference_and_filters_verlet_skin():
    _require_native()
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (5.8, 0.0, 0.0),
            (0.0, 9.5, 0.0),
            (0.0, 0.0, 12.5),
        )
    )
    pairs = np.asarray(
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        dtype=np.intp,
    )
    sigma = 5.95
    epsilon = 0.00029
    switch = 9.0
    cutoff = 12.0

    energy, gradient, count = switched_lj_energy_gradient(
        coordinates, pairs, sigma, epsilon, switch, cutoff
    )
    reference_energy = 0.0
    reference_gradient = np.zeros_like(coordinates)
    reference_count = 0
    for left, right in pairs:
        delta = coordinates[left] - coordinates[right]
        distance = float(np.linalg.norm(delta))
        if distance > cutoff:
            continue
        ratio6 = (sigma / distance) ** 6
        bare = 4.0 * epsilon * (ratio6**2 - ratio6)
        switching = 1.0
        switching_first = 0.0
        if distance > switch:
            reduced = (distance - switch) / (cutoff - switch)
            switching = (
                1.0
                - 10.0 * reduced**3
                + 15.0 * reduced**4
                - 6.0 * reduced**5
            )
            switching_first = (
                -30.0 * reduced**2
                + 60.0 * reduced**3
                - 30.0 * reduced**4
            ) / (cutoff - switch)
        radial_first = (
            24.0
            * epsilon
            * (ratio6 - 2.0 * ratio6**2)
            / distance
            * switching
            + bare * switching_first
        )
        pair_gradient = radial_first * delta / distance
        reference_energy += bare * switching
        reference_gradient[left] += pair_gradient
        reference_gradient[right] -= pair_gradient
        reference_count += 1

    assert count == reference_count
    assert energy == pytest.approx(reference_energy, abs=2.0e-15)
    np.testing.assert_allclose(
        gradient, reference_gradient, atol=2.0e-15, rtol=2.0e-15
    )


def test_native_gfnff_gaussian_bond_derivatives_are_analytic():
    _require_native()
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.7, 0.2, 0.0)))
    bonds = np.asarray(((0, 1),), dtype=np.intp)
    amplitude = np.asarray((-0.2,))
    exponent = np.asarray((0.8,))
    reference = np.asarray((1.4,))
    direction_bohr = np.asarray(((0.1, -0.2, 0.3), (-0.4, 0.2, 0.1)))

    energy, gradient, count = gaussian_bond_energy_gradient(
        coordinates, bonds, amplitude, exponent, reference
    )
    distance = float(np.linalg.norm(coordinates[0] - coordinates[1]))
    radial = GaussianBondPotential(-0.2, 0.8, 1.4).derivatives(distance)
    assert count == 1
    assert energy == pytest.approx(radial.value, abs=2.0e-15)

    product, product_count = gaussian_bond_hessian_vector(
        coordinates,
        bonds,
        amplitude,
        exponent,
        reference,
        direction_bohr,
    )
    step_bohr = 1.0e-5
    bohr_to_angstrom = 0.52917721092
    _, gradient_plus, _ = gaussian_bond_energy_gradient(
        coordinates + step_bohr * bohr_to_angstrom * direction_bohr,
        bonds,
        amplitude,
        exponent,
        reference,
    )
    _, gradient_minus, _ = gaussian_bond_energy_gradient(
        coordinates - step_bohr * bohr_to_angstrom * direction_bohr,
        bonds,
        amplitude,
        exponent,
        reference,
    )
    assert product_count == 1
    np.testing.assert_allclose(
        product,
        (gradient_plus - gradient_minus) / (2.0 * step_bohr),
        atol=2.0e-10,
        rtol=2.0e-10,
    )


def test_native_dynamic_gfnff_bond_matches_sparse_reference():
    _require_native()
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.35, 0.10, 0.0), (2.65, -0.15, 0.2))
    )
    pairs = np.asarray(((0, 1), (1, 2), (0, 2)), dtype=np.intp)
    radii = np.asarray((1.45, 1.50, 1.40))
    bonds = np.asarray(((0, 1), (1, 2)), dtype=np.intp)
    amplitudes = np.asarray((-0.18, -0.13))
    exponents = np.asarray((0.9, 0.7))
    bases = np.asarray((1.20, 1.22))
    coefficients = np.asarray(((0.035, 0.045), (0.045, 0.030)))
    direction = np.asarray(
        ((0.2, -0.1, 0.3), (-0.4, 0.1, 0.0), (0.1, 0.2, -0.2))
    )
    reference = GFNFFDynamicGaussianBondModel(
        pairs, radii, bonds, amplitudes, exponents, bases, coefficients
    )
    energy_reference, gradient_reference, product_reference, _ = reference.evaluate(
        coordinates, direction
    )
    assert product_reference is not None
    energy, gradient, count = dynamic_gaussian_bond_energy_gradient(
        coordinates, pairs, radii, bonds, amplitudes, exponents, bases, coefficients
    )
    product, product_count = dynamic_gaussian_bond_hessian_vector(
        coordinates,
        pairs,
        radii,
        bonds,
        amplitudes,
        exponents,
        bases,
        coefficients,
        direction,
    )
    bohr_to_angstrom = 0.52917721092
    assert count == product_count == 2
    assert energy == pytest.approx(energy_reference, abs=2.0e-15)
    np.testing.assert_allclose(
        gradient,
        gradient_reference * bohr_to_angstrom,
        atol=2.0e-15,
        rtol=2.0e-14,
    )
    np.testing.assert_allclose(
        product,
        product_reference * bohr_to_angstrom**2,
        atol=2.0e-14,
        rtol=2.0e-13,
    )


def test_native_energy_only_preserves_persistent_operator_contract(monkeypatch):
    _require_native()
    coordinates, charges, numbers, _direction = _system()
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference_operator = PersistentGaussianElectrostaticOperator(
        charges, numbers, backend="direct"
    )
    reference = reference_operator.energy(coordinates)

    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    native_operator = PersistentGaussianElectrostaticOperator(
        charges, numbers, backend="direct"
    )
    accelerated = native_operator.energy(coordinates)
    assert accelerated == pytest.approx(reference, abs=2.0e-13)
    assert native_operator.penetration_pairs.rebuild_count == 1
    assert native_operator.evaluation_count == 1


def test_native_pair_list_correction_matches_python_for_fmm(monkeypatch):
    _require_native()
    coordinates, charges, numbers, direction = _system(72)
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    try:
        reference_operator = PersistentGaussianElectrostaticOperator(
            charges,
            numbers,
            backend="fmm",
            fmm_precision=1.0e-11,
        )
    except RuntimeError:
        pytest.skip("optional Laplace FMM backend is unavailable")
    reference = reference_operator.evaluate(coordinates)
    reference_energy = reference_operator.energy(coordinates)
    reference_product = reference_operator.hessian_vector_product(
        coordinates,
        direction,
    )

    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    accelerated_operator = PersistentGaussianElectrostaticOperator(
        charges,
        numbers,
        backend="fmm",
        fmm_precision=1.0e-11,
    )
    accelerated = accelerated_operator.evaluate(coordinates)
    accelerated_energy = accelerated_operator.energy(coordinates)
    accelerated_product = accelerated_operator.hessian_vector_product(
        coordinates,
        direction,
    )

    assert accelerated.pair_correction_count == reference.pair_correction_count
    assert accelerated.energy_hartree == pytest.approx(
        reference.energy_hartree, abs=2.0e-13
    )
    assert accelerated_energy == pytest.approx(reference_energy, abs=2.0e-13)
    np.testing.assert_allclose(
        accelerated.gradient_hartree_per_bohr,
        reference.gradient_hartree_per_bohr,
        atol=2.0e-13,
        rtol=2.0e-13,
    )
    np.testing.assert_allclose(
        accelerated_product,
        reference_product,
        atol=2.0e-13,
        rtol=2.0e-13,
    )
    assert accelerated_operator.penetration_pairs.rebuild_count == 1
    assert accelerated_operator.penetration_pairs.reuse_count == 2


def test_native_damped_exppe_preserves_all_seed_derivative_tiers(monkeypatch):
    _require_native()
    from matrix_architect import compile_zaff_seed_model
    from matrix_zaff.seed_runtime import (
        _seed_energy_gradient,
        _seed_hessian_vector_product,
        evaluate_zaff_seed_energy,
    )

    water = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.2390, 0.9270, 0.0))
    )
    coordinates = np.vstack((water, water + np.asarray((3.7, 0.2, -0.1))))
    atoms = ("O", "H", "H", "O", "H", "H")
    charges = (-0.84844, 0.42422, 0.42422) * 2
    model = compile_zaff_seed_model(atoms, coordinates, charges)
    trial = coordinates + np.linspace(-0.004, 0.004, coordinates.size).reshape(
        coordinates.shape
    )
    direction = np.linspace(0.01, -0.01, coordinates.size)

    results = {}
    for backend in ("python", "compiled"):
        monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", backend)
        energy, _execution = evaluate_zaff_seed_energy(model, trial)
        gradient_energy, gradient, _execution = _seed_energy_gradient(
            model, trial
        )
        product = _seed_hessian_vector_product(model, trial, direction)
        results[backend] = (energy, gradient_energy, gradient, product)

    assert results["compiled"][0] == pytest.approx(results["python"][0], abs=2.0e-13)
    assert results["compiled"][1] == pytest.approx(results["python"][1], abs=2.0e-13)
    np.testing.assert_allclose(
        results["compiled"][2],
        results["python"][2],
        atol=2.0e-13,
        rtol=2.0e-13,
    )
    np.testing.assert_allclose(
        results["compiled"][3],
        results["python"][3],
        atol=2.0e-12,
        rtol=2.0e-12,
    )


def test_all_pair_inverse_distance_wall_is_smooth_and_backend_invariant(
    monkeypatch,
):
    _require_native()
    from copy import deepcopy

    from matrix_architect import compile_zaff_seed_model
    from matrix_zaff.seed_runtime import (
        _seed_energy_gradient,
    )

    reference = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)))
    model = compile_zaff_seed_model(("H", "H"), reference, (0.0, 0.0))
    nonbonded = deepcopy(model)
    nonbonded["bonds"] = []
    collapsed = np.asarray(((0.0, 0.0, 0.0), (0.30, 0.0, 0.0)))
    values = {}
    for backend in ("python", "compiled"):
        monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", backend)
        values[backend] = _seed_energy_gradient(nonbonded, collapsed)
    assert values["python"][0] > 1.0e-3
    assert np.max(np.abs(values["python"][1])) > 1.0e-2
    assert values["compiled"][0] == pytest.approx(values["python"][0], abs=2.0e-12)
    np.testing.assert_allclose(
        values["compiled"][1], values["python"][1], atol=2.0e-11, rtol=2.0e-11
    )


def test_gfnff_gaussian_bond_record_preserves_seed_runtime_parity(monkeypatch):
    _require_native()
    from matrix_architect import compile_zaff_seed_model
    from matrix_zaff.seed_runtime import (
        _seed_energy_gradient,
        _seed_hessian_vector_product,
        evaluate_zaff_seed_energy,
    )

    atoms = ("C", "H", "H", "H", "H")
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.63, 0.63, 0.63),
            (-0.63, -0.63, 0.63),
            (-0.63, 0.63, -0.63),
            (0.63, -0.63, -0.63),
        )
    )
    model = deepcopy(compile_zaff_seed_model(atoms, coordinates))
    original = model["bonds"][0]
    model["bonds"][0] = {
        "atoms": original["atoms"],
        "functional_form": "GFNFF_GAUSSIAN",
        "amplitude_hartree": -0.18,
        "exponent_per_angstrom2": 0.75,
        "r0_angstrom": 1.08,
        "source": "xTB-6.7.1 GFN-FF parity fixture",
    }
    trial = coordinates + np.linspace(-0.003, 0.003, coordinates.size).reshape(
        coordinates.shape
    )
    direction = np.linspace(0.01, -0.01, coordinates.size)

    results = {}
    for backend in ("python", "compiled"):
        monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", backend)
        energy, _execution = evaluate_zaff_seed_energy(model, trial)
        gradient_energy, gradient, _execution = _seed_energy_gradient(model, trial)
        product = _seed_hessian_vector_product(model, trial, direction)
        results[backend] = (energy, gradient_energy, gradient, product)

    assert results["compiled"][0] == pytest.approx(results["python"][0], abs=2.0e-13)
    assert results["compiled"][1] == pytest.approx(results["python"][1], abs=2.0e-13)
    np.testing.assert_allclose(
        results["compiled"][2], results["python"][2], atol=2.0e-12, rtol=2.0e-12
    )
    np.testing.assert_allclose(
        results["compiled"][3], results["python"][3], atol=2.0e-12, rtol=2.0e-12
    )


def test_auto_policy_keeps_trivial_workloads_on_python(monkeypatch):
    _require_native()
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "auto")
    selected = native_zaff_backend(1)
    assert selected.name == "python"
    assert "threshold" in selected.reason


def test_native_coupled_angle_torsion_derivatives_match_python():
    _require_native()
    from matrix_chem import Primitive, eval_primitive, primitive_b_matrix
    from matrix_zaff.bonded import (
        BondOrderDampedAnglePotential,
        BondOrderDampedTorsionPotential,
        BondOrderRadialFactor,
        UFFFourierTerm,
    )
    from matrix_zaff.native_kernels import (
        local_valence_energy_gradient,
        local_valence_hessian_vector,
    )
    from matrix_zaff.seed_runtime import (
        _internal_term_hessian_vector_product,
        _seed_local_valence_arrays,
    )

    coordinates = np.asarray(
        (
            (0.00, 0.10, -0.15),
            (1.31, -0.22, 0.16),
            (2.48, 0.56, -0.08),
            (3.72, 0.04, 0.61),
        )
    )
    radial = (
        {
            "reference_distance_angstrom": 1.38,
            "covalent_radius_sum_angstrom": 1.52,
            "taper_start_angstrom": 1.45,
            "taper_cutoff_angstrom": 2.20,
        },
        {
            "reference_distance_angstrom": 1.42,
            "covalent_radius_sum_angstrom": 1.50,
            "taper_start_angstrom": 1.48,
            "taper_cutoff_angstrom": 2.25,
        },
        {
            "reference_distance_angstrom": 1.44,
            "covalent_radius_sum_angstrom": 1.53,
            "taper_start_angstrom": 1.47,
            "taper_cutoff_angstrom": 2.30,
        },
    )
    angle_record = {
        "atoms": [0, 1, 2],
        "k_hartree_per_radian2": 0.061,
        "theta0_radian": 1.92,
        "radial_factors": list(radial[:2]),
    }
    torsion_record = {
        "atoms": [0, 1, 2, 3],
        "radial_factors": list(radial),
        "terms": [
            {
                "amplitude_hartree": 0.0018,
                "periodicity": 1,
                "phase_radian": 0.2,
            },
            {
                "amplitude_hartree": 0.0027,
                "periodicity": 3,
                "phase_radian": 3.0,
            },
        ],
    }
    arrays = _seed_local_valence_arrays(
        {"angles": (angle_record,), "torsions": (torsion_record,)}
    )
    angle_primitives = (
        Primitive("bond", (0, 1)),
        Primitive("bond", (1, 2)),
        Primitive("angle", (0, 1, 2)),
    )
    torsion_primitives = (
        Primitive("bond", (0, 1)),
        Primitive("bond", (1, 2)),
        Primitive("bond", (2, 3)),
        Primitive("dihedral", (0, 1, 2, 3)),
    )
    factors = tuple(
        BondOrderRadialFactor(
            item["reference_distance_angstrom"],
            item["covalent_radius_sum_angstrom"],
            taper_start=item["taper_start_angstrom"],
            taper_cutoff=item["taper_cutoff_angstrom"],
        )
        for item in radial
    )
    angle_internal = BondOrderDampedAnglePotential(
        2.0 * angle_record["k_hartree_per_radian2"],
        angle_record["theta0_radian"],
        factors[0],
        factors[1],
    ).derivatives(
        *(eval_primitive(item, coordinates) for item in angle_primitives)
    )
    terms = tuple(
        UFFFourierTerm(
            item["amplitude_hartree"],
            item["periodicity"],
            item["phase_radian"],
        )
        for item in torsion_record["terms"]
    )
    torsion_internal = BondOrderDampedTorsionPotential(
        factors[0], factors[1], factors[2], terms
    ).derivatives(
        *(eval_primitive(item, coordinates) for item in torsion_primitives)
    )
    primitives = angle_primitives + torsion_primitives
    internal_gradient = np.concatenate(
        (angle_internal.gradient, torsion_internal.gradient)
    )
    reference_energy = angle_internal.energy + torsion_internal.energy
    reference_gradient = (
        primitive_b_matrix(primitives, coordinates).T
        @ internal_gradient
        * 0.52917721092
    )
    direction = np.linspace(-0.03, 0.025, coordinates.size)
    reference_product = _internal_term_hessian_vector_product(
        angle_primitives,
        angle_internal.gradient,
        angle_internal.hessian,
        coordinates,
        direction,
    )
    reference_product += _internal_term_hessian_vector_product(
        torsion_primitives,
        torsion_internal.gradient,
        torsion_internal.hessian,
        coordinates,
        direction,
    )
    energy, gradient, count = local_valence_energy_gradient(
        coordinates, *arrays
    )
    product, product_count = local_valence_hessian_vector(
        coordinates, *arrays, direction.reshape(coordinates.shape)
    )
    assert count == product_count == 2
    assert energy == pytest.approx(reference_energy, abs=2.0e-13)
    np.testing.assert_allclose(
        gradient.reshape(-1),
        reference_gradient,
        atol=3.0e-12,
        rtol=3.0e-12,
    )
    np.testing.assert_allclose(
        product.reshape(-1),
        reference_product,
        atol=2.0e-11,
        rtol=2.0e-11,
    )


def test_native_linear_bend_hessian_is_regular_at_180_degrees():
    _require_native()
    from matrix_zaff.native_kernels import (
        local_valence_energy_gradient,
        local_valence_hessian,
    )
    from matrix_zaff.seed_runtime import _seed_local_valence_arrays

    coordinates = np.asarray(((-1.1, 0.0, 0.0), (0.0, 0.0, 0.0),
                              (1.2, 0.0, 0.0)))
    radial = [
        {
            "reference_distance_angstrom": distance,
            "covalent_radius_sum_angstrom": 1.5,
            "taper_start_angstrom": 1.8,
            "taper_cutoff_angstrom": 2.5,
        }
        for distance in (1.1, 1.2)
    ]
    arrays = _seed_local_valence_arrays(
        {
            "angles": ({
                "atoms": [0, 1, 2],
                "k_hartree_per_radian2": 0.06,
                "theta0_radian": np.pi,
                "radial_factors": radial,
            },),
            "torsions": (),
        }
    )
    energy, gradient, count = local_valence_energy_gradient(coordinates, *arrays)
    hessian = local_valence_hessian(coordinates, *arrays)
    assert count == 1
    assert energy == pytest.approx(0.0, abs=1.0e-15)
    np.testing.assert_allclose(gradient, 0.0, atol=1.0e-14)
    assert np.all(np.isfinite(hessian))
    np.testing.assert_allclose(hessian, hessian.T, atol=1.0e-14)
    assert np.linalg.eigvalsh(hessian)[-1] > 0.0


def test_small_ring_angle_donor_has_complete_cycle_dissociation_support():
    from copy import deepcopy

    from matrix_architect import compile_zaff_seed_model
    from matrix_zaff.seed_runtime import evaluate_zaff_seed_energy

    atoms = ("C", "C", "C", "H", "H", "H", "H", "H", "H")
    coordinates = np.asarray(
        (
            (0.000000, 0.867815, 0.000000),
            (0.751550, -0.433908, 0.000000),
            (-0.751550, -0.433908, 0.000000),
            (0.000000, 1.448806, 0.909344),
            (0.000000, 1.448806, -0.909344),
            (1.254703, -0.724403, 0.909344),
            (1.254703, -0.724403, -0.909344),
            (-1.254703, -0.724403, 0.909344),
            (-1.254703, -0.724403, -0.909344),
        )
    )
    model = compile_zaff_seed_model(atoms, coordinates)
    assert {record["functional_form"] for record in model["bonds"]} == {
        "INVERSE_POWER_STRETCH"
    }
    corrections = model["ring_angle_corrections"]
    assert len(corrections) == 3
    assert {item["ring_size"] for item in corrections} == {3}
    assert all(len(item["cycle_bonds"]) == 3 for item in corrections)
    assert all(
        sum(
            bond["radial_factor"].get("support_mode") == "COMPACT_C4_PLATEAU"
            for bond in item["cycle_bonds"]
        )
        == 3
        for item in corrections
    )
    assert all(
        np.degrees(item["ring_theta0_radian"]) == pytest.approx(60.0, abs=0.1)
        for item in corrections
    )

    acyclic = deepcopy(model)
    acyclic["ring_angle_corrections"] = []
    intact_delta = (
        evaluate_zaff_seed_energy(model, coordinates)[0]
        - evaluate_zaff_seed_energy(acyclic, coordinates)[0]
    )
    assert abs(intact_delta) > 1.0e-3

    from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM
    from matrix_zaff.seed_runtime import evaluate_zaff_seed_model

    direction = np.random.default_rng(17).normal(size=coordinates.shape)
    direction /= np.linalg.norm(direction)
    step = 1.0e-6
    analytic = evaluate_zaff_seed_model(model, coordinates)
    directional_gradient = float(
        np.sum(
            analytic.gradient_hartree_per_bohr.reshape(coordinates.shape)
            * direction
        )
        / BOHR_TO_ANGSTROM
    )
    numerical_gradient = (
        evaluate_zaff_seed_energy(model, coordinates + step * direction)[0]
        - evaluate_zaff_seed_energy(model, coordinates - step * direction)[0]
    ) / (2.0 * step)
    assert directional_gradient == pytest.approx(numerical_gradient, abs=2.0e-8)

    opened = coordinates.copy()
    opened[1, 0] += 8.0
    opened_delta = (
        evaluate_zaff_seed_energy(model, opened)[0]
        - evaluate_zaff_seed_energy(acyclic, opened)[0]
    )
    assert opened_delta == pytest.approx(0.0, abs=1.0e-14)
