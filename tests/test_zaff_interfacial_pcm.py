from __future__ import annotations

import math

import numpy as np
import pytest

from matrix_zaff import (
    ZAFF_FAST_RIGID_TORSIONAL_ZOOM,
    InterfacialPCMReactionField,
    PlanarDielectricInterface,
    PlanarSpectralCompression,
    attach_interfacial_pcm_reaction_field,
    calibrate_planar_spectral_crossover,
    interfacial_pcm_from_record,
    interfacial_pcm_reaction_field_from_record,
    interfacial_pcm_to_record,
    planar_spectral_platform_fingerprint,
)


def _field(
    dielectric: float = 4.0, *, gap: float = 0.0
) -> InterfacialPCMReactionField:
    return InterfacialPCMReactionField(
        PlanarDielectricInterface(
            origin_bohr=np.asarray((0.0, 0.0, 0.0)),
            normal=np.asarray((0.0, 0.0, 2.0)),
            substrate_dielectric=dielectric,
            exclusion_gap_bohr=gap,
        ),
        gaussian_widths_bohr=1.0e-3,
    )


def test_single_charge_recovers_the_planar_image_solution() -> None:
    field = _field(4.0)
    coordinates = np.asarray(((0.3, -0.2, 2.0),))
    charges = np.asarray((0.7,))

    result = field.reaction_energy_gradient_hessian(coordinates, charges)

    image_factor = -3.0 / 5.0
    expected_energy = image_factor * charges[0] ** 2 / (4.0 * 2.0)
    expected_gradient = np.asarray(
        (0.0, 0.0, -image_factor * charges[0] ** 2 / (4.0 * 2.0**2))
    )
    expected_hessian = np.zeros((3, 3))
    expected_hessian[2, 2] = (
        image_factor * charges[0] ** 2 / (2.0 * 2.0**3)
    )
    assert result.energy_hartree == pytest.approx(expected_energy, abs=1.0e-15)
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr, expected_gradient, atol=1.0e-15
    )
    np.testing.assert_allclose(
        result.hessian_hartree_per_bohr2, expected_hessian, atol=1.0e-15
    )


def test_single_gaussian_image_is_finite_and_matches_erf_penetration() -> None:
    width = 1.2
    height = 0.35
    charge = 0.8
    field = InterfacialPCMReactionField(
        _field(4.0).interface,
        gaussian_widths_bohr=width,
    )
    coordinates = np.asarray(((0.0, 0.0, height),))
    charges = np.asarray((charge,))

    result = field.reaction_energy_gradient_hessian(coordinates, charges)

    factor = field.interface.image_factor
    expected = (
        factor
        * charge**2
        * math.erf(height / width)
        / (4.0 * height)
    )
    point_image = factor * charge**2 / (4.0 * height)
    assert result.energy_hartree == pytest.approx(expected, abs=2.0e-15)
    assert abs(result.energy_hartree) < abs(point_image)
    step = 2.0e-5
    plus = field.reaction_energy(
        coordinates + np.asarray(((0.0, 0.0, step),)),
        charges,
    )
    minus = field.reaction_energy(
        coordinates - np.asarray(((0.0, 0.0, step),)),
        charges,
    )
    numerical = (plus - minus) / (2.0 * step)
    assert result.gradient_hartree_per_bohr[2] == pytest.approx(
        numerical, abs=2.0e-10
    )


def test_interfacial_pcm_fails_closed_without_gaussian_widths() -> None:
    field = InterfacialPCMReactionField(_field(4.0).interface)
    with pytest.raises(ValueError, match="point images are forbidden"):
        field.reaction_energy(
            np.asarray(((0.0, 0.0, 1.0),)),
            np.asarray((1.0,)),
        )


def test_interfacial_potential_supports_independent_gaussian_probe_widths() -> None:
    field = _field(6.0)
    coordinates = np.asarray(((0.0, 0.0, 1.0), (0.3, -0.2, 1.5)))
    charges = np.asarray((0.7, -0.4))
    targets = np.asarray(((0.2, 0.1, 2.0),))
    potential = field.reaction_potential(
        coordinates,
        charges,
        targets_bohr=targets,
        target_gaussian_widths_bohr=0.8,
    )
    assert potential.shape == (1,)
    assert np.all(np.isfinite(potential))
    with pytest.raises(ValueError, match="explicit target widths"):
        field.reaction_potential(
            coordinates,
            charges,
            targets_bohr=targets,
        )


def test_interfacial_pcm_gradient_hessian_and_hvp_are_analytic() -> None:
    field = InterfacialPCMReactionField(
        PlanarDielectricInterface(
            origin_bohr=np.asarray((0.2, -0.1, 0.3)),
            normal=np.asarray((0.3, -0.2, 0.9)),
            substrate_dielectric=12.0,
            exclusion_gap_bohr=0.15,
        ),
        gaussian_widths_bohr=1.0e-3,
    )
    normal = field.interface.normal
    tangent = np.asarray((normal[1], -normal[0], 0.0))
    tangent /= np.linalg.norm(tangent)
    other = np.cross(normal, tangent)
    origin = field.interface.origin_bohr
    coordinates = np.asarray(
        (
            origin + 1.3 * normal + 0.2 * tangent,
            origin + 2.1 * normal - 0.4 * tangent + 0.1 * other,
            origin + 1.7 * normal + 0.3 * other,
        )
    )
    charges = np.asarray((-0.8, 0.5, 0.3))
    direction = np.asarray(
        ((0.2, -0.1, 0.3), (-0.4, 0.2, 0.1), (0.1, 0.3, -0.2))
    )

    second = field.reaction_energy_gradient_hessian(coordinates, charges)
    analytic_hvp = field.hessian_vector_product(
        coordinates, charges, direction
    )
    step = 2.0e-5
    plus_energy, plus_gradient = field.reaction_energy_gradient(
        coordinates + step * direction, charges
    )
    minus_energy, minus_gradient = field.reaction_energy_gradient(
        coordinates - step * direction, charges
    )
    numerical_directional_gradient = (plus_energy - minus_energy) / (2.0 * step)
    numerical_hvp = (plus_gradient - minus_gradient).reshape(-1) / (2.0 * step)

    assert numerical_directional_gradient == pytest.approx(
        np.dot(second.gradient_hartree_per_bohr, direction.reshape(-1)),
        abs=2.0e-10,
    )
    np.testing.assert_allclose(analytic_hvp, numerical_hvp, atol=3.0e-10)
    np.testing.assert_allclose(
        second.hessian_hartree_per_bohr2 @ direction.reshape(-1),
        analytic_hvp,
        atol=2.0e-13,
    )
    np.testing.assert_allclose(
        second.hessian_hartree_per_bohr2,
        second.hessian_hartree_per_bohr2.T,
        atol=2.0e-14,
    )


def test_interfacial_kernel_directional_product_matches_finite_difference() -> None:
    field = _field(78.4)
    coordinates = np.asarray(
        ((-0.4, 0.1, 1.2), (0.8, -0.3, 2.0), (0.2, 0.7, 1.6))
    )
    charges = np.asarray((-0.7, 0.4, 0.3))
    direction = np.asarray(
        ((0.2, 0.1, -0.1), (-0.1, 0.3, 0.2), (0.4, -0.2, 0.1))
    )
    analytic = field.kernel_directional_product(
        coordinates, charges, direction
    )
    step = 2.0e-5
    numerical = (
        field.kernel_product(coordinates + step * direction, charges)
        - field.kernel_product(coordinates - step * direction, charges)
    ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, atol=2.0e-10)


def test_spectral_compression_matches_direct_analytic_derivatives() -> None:
    pytest.importorskip("fmm3dpy")
    rng = np.random.default_rng(18431)
    coordinates = np.empty((72, 3))
    coordinates[:, :2] = rng.normal(scale=5.0, size=(72, 2))
    coordinates[:, 2] = rng.uniform(1.1, 6.0, size=72)
    charges = rng.normal(scale=0.25, size=72)
    direction = rng.normal(size=(72, 3))
    field = _field(18.0)

    direct_energy, direct_gradient = field.reaction_energy_gradient(
        coordinates, charges, backend="direct"
    )
    spectral_energy, spectral_gradient = field.reaction_energy_gradient(
        coordinates,
        charges,
        backend="spectral",
        fmm_precision=1.0e-11,
    )
    direct_hvp = field.hessian_vector_product(
        coordinates, charges, direction, backend="direct"
    )
    spectral_hvp = field.hessian_vector_product(
        coordinates,
        charges,
        direction,
        backend="spectral",
        fmm_precision=1.0e-11,
    )
    direct_kernel_dot = field.kernel_directional_product(
        coordinates, charges, direction, backend="direct"
    )
    spectral_kernel_dot = field.kernel_directional_product(
        coordinates,
        charges,
        direction,
        backend="spectral",
        fmm_precision=1.0e-11,
    )

    assert spectral_energy == pytest.approx(direct_energy, abs=2.0e-10)
    np.testing.assert_allclose(spectral_gradient, direct_gradient, atol=2.0e-10)
    np.testing.assert_allclose(spectral_hvp, direct_hvp, atol=2.0e-9)
    np.testing.assert_allclose(
        spectral_kernel_dot, direct_kernel_dot, atol=2.0e-9
    )
    diagnostics = field.spectral_diagnostics(72, backend="spectral")
    assert diagnostics["method"] == "ADAPTIVE_SPHERICAL_HARMONIC_FMM"
    assert diagnostics["near_field"] == "EXACT"

    directions = np.stack((direction, -0.3 * direction, rng.normal(size=direction.shape)))
    batched_direct = field.hessian_vector_products(
        coordinates, charges, directions, backend="direct"
    )
    batched_spectral = field.hessian_vector_products(
        coordinates,
        charges,
        directions,
        backend="spectral",
        fmm_precision=1.0e-11,
    )
    np.testing.assert_allclose(
        batched_direct[0], direct_hvp, atol=2.0e-13
    )
    np.testing.assert_allclose(
        batched_spectral, batched_direct, atol=2.0e-9
    )


def test_spectral_request_falls_back_to_exact_gaussian_direct_kernel() -> None:
    pytest.importorskip("fmm3dpy")
    field = _field(15.0)
    coordinates = np.asarray(
        ((-0.4, 0.1, 1.2), (0.8, -0.3, 2.0), (0.2, 0.7, 1.6))
    )
    charges = np.asarray((-0.7, 0.4, 0.3))
    direction = np.asarray(
        ((0.2, 0.1, -0.1), (-0.1, 0.3, 0.2), (0.4, -0.2, 0.1))
    )
    audited = field.hessian_vector_product(
        coordinates,
        charges,
        direction,
        backend="spectral",
        fmm_precision=1.0e-10,
    )
    direct = field.hessian_vector_product(
        coordinates, charges, direction, backend="direct"
    )
    np.testing.assert_allclose(audited, direct, atol=2.0e-15)
    detailed, telemetry = field.hessian_vector_products_with_telemetry(
        coordinates,
        charges,
        direction[None, :, :],
        backend="spectral",
        fmm_precision=1.0e-10,
    )
    np.testing.assert_allclose(detailed[0], direct, atol=2.0e-15)
    assert telemetry["selected_backend"] == "fmm"
    assert telemetry["actual_backend"] == "direct"
    assert telemetry["fallback_to_direct"]
    assert telemetry["penetration_model"] == "ERF_GAUSSIAN_ALL_IMAGE_PAIRS"
    assert telemetry["elapsed_seconds"] > 0.0


def test_execution_telemetry_reports_backend_audit_and_elapsed_time() -> None:
    pytest.importorskip("fmm3dpy")
    field = _field(12.0)
    coordinates = np.asarray(
        ((-0.4, 0.1, 1.2), (0.8, -0.3, 2.0), (0.2, 0.7, 1.6))
    )
    charges = np.asarray((-0.7, 0.4, 0.3))
    result = field.evaluate(
        coordinates,
        charges,
        backend="spectral",
        fmm_precision=1.0e-10,
    )
    assert result.telemetry["operation"] == "energy_gradient"
    assert result.telemetry["selected_backend"] == "fmm"
    assert result.telemetry["actual_backend"] == "blocked_gaussian_direct"
    assert result.telemetry["fallback_to_direct"]
    assert result.telemetry["spectral_order"] == "FMM3D_AUTOMATIC"
    assert result.telemetry["penetration_model"] == "ERF_GAUSSIAN_ALL_IMAGE_PAIRS"
    assert result.telemetry["elapsed_seconds"] > 0.0


def test_machine_crossover_calibration_is_fingerprinted_and_serializable() -> None:
    pytest.importorskip("fmm3dpy")
    interface = _field(7.0).interface
    calibrated = calibrate_planar_spectral_crossover(
        interface,
        candidate_site_counts=(8, 12),
        repeats=1,
        seed=91,
    )
    assert calibrated.minimum_sites in {8, 12, 48}
    assert (
        calibrated.calibrated_platform
        == planar_spectral_platform_fingerprint()
    )
    record = interfacial_pcm_to_record(
        interface,
        gaussian_widths_bohr=1.0,
        spectral_compression=calibrated,
    )
    restored = interfacial_pcm_reaction_field_from_record(record)
    assert restored.spectral_compression == calibrated

    foreign = InterfacialPCMReactionField(
        interface,
        PlanarSpectralCompression(
            minimum_sites=1,
            calibrated_platform="different-machine",
        ),
        gaussian_widths_bohr=1.0e-3,
    )
    assert foreign.spectral_diagnostics(32)["selected_backend"] == "direct"


def test_operator_specific_crossovers_are_selected_independently() -> None:
    pytest.importorskip("fmm3dpy")
    policy = PlanarSpectralCompression(
        minimum_sites=50,
        energy_gradient_minimum_sites=100,
        hvp_minimum_sites=5,
        batched_hvp_minimum_sites=7,
        charge_response_minimum_sites=9,
        calibrated_platform=planar_spectral_platform_fingerprint(),
    )
    field = InterfacialPCMReactionField(
        _field(8.0).interface, policy, gaussian_widths_bohr=1.0e-3
    )
    assert (
        field.spectral_diagnostics(
            8, operation="energy_gradient"
        )["selected_backend"]
        == "direct"
    )
    assert (
        field.spectral_diagnostics(8, operation="hvp")["selected_backend"]
        == "fmm"
    )
    assert (
        field.spectral_diagnostics(
            8, operation="batched_hvp"
        )["selected_backend"]
        == "fmm"
    )
    assert (
        field.spectral_diagnostics(
            8, operation="charge_response"
        )["selected_backend"]
        == "direct"
    )


def test_interfacial_pcm_has_regular_vacuum_and_conductor_limits() -> None:
    coordinates = np.asarray(((0.0, 0.0, 1.5), (0.7, 0.2, 2.0)))
    charges = np.asarray((0.6, -0.4))
    vacuum = _field(1.0)
    conductor = _field(math.inf)
    high_dielectric = _field(1.0e14)

    vacuum_result = vacuum.reaction_energy_gradient_hessian(
        coordinates, charges
    )
    assert vacuum_result.energy_hartree == 0.0
    np.testing.assert_array_equal(vacuum_result.gradient_hartree_per_bohr, 0.0)
    np.testing.assert_array_equal(vacuum_result.hessian_hartree_per_bohr2, 0.0)
    assert conductor.reaction_energy(coordinates, charges) == pytest.approx(
        high_dielectric.reaction_energy(coordinates, charges), rel=3.0e-14
    )


def test_persistent_image_operator_reuses_the_fixed_dense_kernel() -> None:
    field = _field(9.0)
    coordinates = np.asarray(
        ((-0.4, 0.1, 1.2), (0.8, -0.3, 2.0), (0.2, 0.7, 1.6))
    )
    charges = np.asarray((-0.7, 0.4, 0.3))
    direction = np.asarray(
        ((0.2, 0.1, -0.1), (-0.1, 0.3, 0.2), (0.4, -0.2, 0.1))
    )
    operator = field.compile_persistent_operator(coordinates, backend="direct")

    assert operator.dense_kernel is not None
    np.testing.assert_allclose(
        operator.matrix_vector(charges),
        field.kernel_product(coordinates, charges, backend="direct"),
        atol=2.0e-15,
    )
    np.testing.assert_allclose(
        operator.directional_matrix_vector(charges, direction),
        field.kernel_directional_product(
            coordinates, charges, direction, backend="direct"
        ),
        atol=2.0e-15,
    )
    assert not operator.coordinates_bohr.flags.writeable
    assert not operator.dense_kernel.flags.writeable


def test_persistent_hierarchy_partitions_fixed_geometry_once() -> None:
    pytest.importorskip("fmm3dpy")
    rng = np.random.default_rng(602)
    coordinates = np.empty((96, 3))
    coordinates[:, :2] = rng.normal(scale=7.0, size=(96, 2))
    coordinates[:, 2] = rng.uniform(1.0, 6.0, size=96)
    field = _field(10.0)
    operator = field.compile_persistent_operator(
        coordinates,
        backend="spectral",
    )
    assert operator.hierarchy is not None
    hierarchy = operator.hierarchy
    coverage = np.zeros((len(coordinates), len(coordinates)), dtype=int)
    for left_id, right_id in hierarchy.near_blocks + hierarchy.far_blocks:
        left = hierarchy.clusters[left_id].indices
        right = hierarchy.clusters[right_id].indices
        if left_id == right_id:
            for position, row in enumerate(left):
                for column in left[position:]:
                    coverage[min(row, column), max(row, column)] += 1
        else:
            for row in left:
                for column in right:
                    coverage[min(row, column), max(row, column)] += 1
    np.testing.assert_array_equal(
        coverage[np.triu_indices(len(coordinates))],
        1,
    )
    diagnostics = hierarchy.diagnostics()
    assert diagnostics["cluster_count"] > 1
    assert diagnostics["near_block_count"] > 0
    assert diagnostics["far_block_count"] > 0


def test_symmetric_hmatrix_compresses_persistent_charge_response() -> None:
    rng = np.random.default_rng(711)
    coordinates = np.empty((768, 3))
    coordinates[:, :2] = rng.normal(scale=15.0, size=(768, 2))
    coordinates[:, 2] = rng.uniform(1.2, 7.0, size=768)
    charges = rng.normal(scale=0.3, size=768)
    probe = rng.normal(scale=0.3, size=768)
    policy = PlanarSpectralCompression(
        hierarchical_minimum_sites=64,
        hierarchical_relative_tolerance=1.0e-8,
        hierarchical_max_rank=128,
    )
    field = InterfacialPCMReactionField(
        _field(14.0).interface, policy, gaussian_widths_bohr=1.0e-3
    )
    operator = field.compile_persistent_operator(
        coordinates,
        backend="direct",
    )
    assert operator.selected_backend == "hierarchical"
    assert operator.hierarchical_kernel is not None
    compressed = operator.matrix_vector(charges)
    reference = field.kernel_product(
        coordinates,
        charges,
        backend="direct",
    )
    np.testing.assert_allclose(compressed, reference, rtol=2.0e-7, atol=2.0e-7)
    left = float(probe @ operator.matrix_vector(charges))
    right = float(charges @ operator.matrix_vector(probe))
    assert left == pytest.approx(right, abs=2.0e-12)
    diagnostics = operator.hierarchical_kernel.diagnostics()
    assert diagnostics["low_rank_block_count"] > 0
    assert diagnostics["compression_ratio"] < 1.0
    assert diagnostics["maximum_relative_truncation_error"] <= 1.0e-8


def test_vectorized_geometry_batch_matches_independent_energies() -> None:
    rng = np.random.default_rng(9137)
    base = np.asarray(
        ((-0.4, 0.1, 1.2), (0.8, -0.3, 2.0), (0.2, 0.7, 1.6))
    )
    geometries = base[None, :, :] + rng.normal(scale=0.04, size=(23, 3, 3))
    charges = np.asarray((-0.7, 0.4, 0.3))
    field = _field(11.0)
    batched = field.reaction_batch_energies(
        geometries,
        charges,
        backend="direct",
        geometry_chunk_size=5,
    )
    independent = np.asarray(
        [
            field.reaction_energy(geometry, charges, backend="direct")
            for geometry in geometries
        ]
    )
    np.testing.assert_allclose(batched, independent, atol=2.0e-15)


def test_native_planar_direct_gradient_and_hvp_match_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from matrix_zaff.native_kernels import native_zaff_build_info

    if not native_zaff_build_info()["available"]:
        pytest.skip("optional native ZAFF extension is unavailable")
    rng = np.random.default_rng(441)
    coordinates = np.empty((24, 3))
    coordinates[:, :2] = rng.normal(scale=3.0, size=(24, 2))
    coordinates[:, 2] = rng.uniform(1.0, 5.0, size=24)
    charges = rng.normal(scale=0.2, size=24)
    direction = rng.normal(size=(24, 3))
    directions = rng.normal(size=(6, 24, 3))
    field = _field(13.0)
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference = field.reaction_energy_gradient(
        coordinates, charges, backend="direct"
    )
    reference_hvp = field.hessian_vector_product(
        coordinates, charges, direction, backend="direct"
    )
    reference_hvps = field.hessian_vector_products(
        coordinates, charges, directions, backend="direct"
    )
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    accelerated = field.reaction_energy_gradient(
        coordinates, charges, backend="direct"
    )
    accelerated_hvp = field.hessian_vector_product(
        coordinates, charges, direction, backend="direct"
    )
    accelerated_hvps = field.hessian_vector_products(
        coordinates, charges, directions, backend="direct"
    )
    assert accelerated[0] == pytest.approx(reference[0], abs=2.0e-13)
    np.testing.assert_allclose(accelerated[1], reference[1], atol=2.0e-13)
    np.testing.assert_allclose(accelerated_hvp, reference_hvp, atol=2.0e-13)
    np.testing.assert_allclose(
        accelerated_hvps,
        reference_hvps,
        atol=2.0e-13,
    )


def test_interfacial_pcm_is_rigidly_covariant() -> None:
    base = _field(8.5)
    coordinates = np.asarray(
        ((-0.4, 0.1, 1.2), (0.8, -0.3, 2.0), (0.2, 0.7, 1.6))
    )
    charges = np.asarray((-0.7, 0.4, 0.3))
    angle = 0.63
    rotation = np.asarray(
        (
            (math.cos(angle), -math.sin(angle), 0.0),
            (math.sin(angle), math.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    tilt = np.asarray(
        (
            (1.0, 0.0, 0.0),
            (0.0, math.cos(0.41), -math.sin(0.41)),
            (0.0, math.sin(0.41), math.cos(0.41)),
        )
    )
    rotation = tilt @ rotation
    translation = np.asarray((1.2, -0.7, 0.4))
    transformed_coordinates = coordinates @ rotation.T + translation
    transformed = InterfacialPCMReactionField(
        PlanarDielectricInterface(
            origin_bohr=translation,
            normal=rotation @ base.interface.normal,
            substrate_dielectric=8.5,
        ),
        gaussian_widths_bohr=1.0e-3,
    )

    reference = base.reaction_energy_gradient_hessian(coordinates, charges)
    result = transformed.reaction_energy_gradient_hessian(
        transformed_coordinates, charges
    )
    cartesian_rotation = np.kron(np.eye(len(coordinates)), rotation)
    assert result.energy_hartree == pytest.approx(
        reference.energy_hartree, abs=2.0e-15
    )
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr,
        cartesian_rotation @ reference.gradient_hartree_per_bohr,
        atol=2.0e-14,
    )
    np.testing.assert_allclose(
        result.hessian_hartree_per_bohr2,
        cartesian_rotation
        @ reference.hessian_hartree_per_bohr2
        @ cartesian_rotation.T,
        atol=3.0e-14,
    )
    diagnostics = base.physical_diagnostics(coordinates, strict=True)
    assert diagnostics["passed"]
    assert diagnostics["reciprocity_max_abs_error"] < 1.0e-14
    assert diagnostics["parallel_translation_max_abs_error"] < 1.0e-14
    assert diagnostics["largest_kernel_eigenvalue"] <= 1.0e-11


def test_interfacial_pcm_record_attach_and_exclusion_contract() -> None:
    from matrix_architect import CPCMConfinement, attach_cpcm_reaction_field
    from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM

    interface = PlanarDielectricInterface(
        origin_bohr=np.asarray((0.0, 0.0, -0.5)),
        normal=np.asarray((0.0, 0.0, 1.0)),
        substrate_dielectric=6.0,
        exclusion_gap_bohr=0.4,
    )
    compression = PlanarSpectralCompression(
        relative_tolerance=2.0e-9,
        minimum_sites=48,
        direct_block_size=19,
    )
    record = interfacial_pcm_to_record(
        interface,
        spectral_compression=compression,
        gaussian_widths_bohr=1.0e-3,
    )
    restored = interfacial_pcm_from_record(record)
    restored_field = interfacial_pcm_reaction_field_from_record(record)
    np.testing.assert_allclose(restored.origin_bohr, interface.origin_bohr)
    np.testing.assert_allclose(restored.normal, interface.normal)
    assert restored.substrate_dielectric == 6.0
    assert restored.exclusion_gap_bohr == 0.4
    assert restored_field.spectral_compression == compression
    molecular_units = PlanarDielectricInterface.from_angstrom(
        np.asarray((0.0, 0.0, -1.0)),
        np.asarray((0.0, 0.0, 1.0)),
        6.0,
        exclusion_gap_angstrom=0.5,
    )
    np.testing.assert_allclose(
        molecular_units.origin_bohr,
        np.asarray((0.0, 0.0, -1.0)) / BOHR_TO_ANGSTROM,
    )
    assert molecular_units.exclusion_gap_bohr == pytest.approx(
        0.5 / BOHR_TO_ANGSTROM
    )
    attached = attach_interfacial_pcm_reaction_field(
        {"atoms": ["H"]},
        interface,
        spectral_compression=compression,
        gaussian_widths_bohr=1.0e-3,
    )
    assert attached["interfacial_pcm_reaction_field"] == record
    with pytest.raises(ValueError, match="alternative reaction fields"):
        attach_interfacial_pcm_reaction_field(
            {"cpcm_reaction_field": {"schema": "placeholder"}},
            interface,
            gaussian_widths_bohr=1.0e-3,
        )
    with pytest.raises(ValueError, match="alternative reaction fields"):
        attach_cpcm_reaction_field(
            attached,
            CPCMConfinement(
                np.zeros(3), np.full(3, 5.0), np.eye(3)
            ),
        )
    with pytest.raises(ValueError, match="exclusion gap"):
        InterfacialPCMReactionField(interface).reaction_energy(
            np.asarray(((0.0, 0.0, -0.2),)), np.asarray((1.0,))
        )


def test_zaff_seed_runtime_executes_the_interfacial_reaction_field() -> None:
    from matrix_architect import build_zaff_seed_force_field
    from matrix_zaff import evaluate_zaff_seed_model
    from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM

    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 4.0), (0.9572, 0.0, 4.0), (-0.2390, 0.9270, 4.0))
    )
    charges = np.asarray((-0.8, 0.4, 0.4))
    seed = build_zaff_seed_force_field(atoms, coordinates, charges)
    model = seed.metadata["diagonal_seed_model"]
    runtime_charges = np.asarray(
        [float(item["atomic_charge"]) for item in model["nonbonded_atoms"]]
    )
    interface = PlanarDielectricInterface(
        origin_bohr=np.zeros(3),
        normal=np.asarray((0.0, 0.0, 1.0)),
        substrate_dielectric=20.0,
    )
    runtime_widths = np.asarray(
        [
            float(item["gaussian_width_bohr"])
            for item in model["charge_response"]["sites"]
        ]
    )
    embedded = attach_interfacial_pcm_reaction_field(
        model, interface, gaussian_widths_bohr=runtime_widths
    )

    vacuum = evaluate_zaff_seed_model(
        model,
        coordinates,
        hessian=True,
        zoom_level=ZAFF_FAST_RIGID_TORSIONAL_ZOOM,
    )
    result = evaluate_zaff_seed_model(
        embedded,
        coordinates,
        hessian=True,
        zoom_level=ZAFF_FAST_RIGID_TORSIONAL_ZOOM,
    )
    expected = InterfacialPCMReactionField(
        interface, gaussian_widths_bohr=runtime_widths
    ).reaction_energy_gradient_hessian(
        coordinates / BOHR_TO_ANGSTROM, runtime_charges
    )

    assert result.energy_hartree - vacuum.energy_hartree == pytest.approx(
        expected.energy_hartree, abs=2.0e-12
    )
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr
        - vacuum.gradient_hartree_per_bohr,
        expected.gradient_hartree_per_bohr,
        atol=2.0e-11,
    )
    np.testing.assert_allclose(
        result.hessian_hartree_per_bohr2
        - vacuum.hessian_hartree_per_bohr2,
        expected.hessian_hartree_per_bohr2,
        atol=2.0e-10,
    )
    assert result.execution["cpcm_backend"] == "DISABLED"
    assert (
        result.execution["reaction_field_backend"]
        == "PLANAR_DIELECTRIC_GAUSSIAN_ERF_IMAGES_ANALYTIC"
    )
    assert result.execution["interfacial_hessian_batch_size"] == 32
    relaxed = evaluate_zaff_seed_model(embedded, coordinates, hessian=True)
    assert np.isfinite(relaxed.energy_hartree)
    assert np.all(np.isfinite(relaxed.gradient_hartree_per_bohr))
    np.testing.assert_allclose(
        relaxed.hessian_hartree_per_bohr2,
        relaxed.hessian_hartree_per_bohr2.T,
        atol=2.0e-12,
    )
    assert (
        relaxed.execution["reaction_field_backend"]
        == "PLANAR_DIELECTRIC_GAUSSIAN_ERF_IMAGES_ANALYTIC"
    )
