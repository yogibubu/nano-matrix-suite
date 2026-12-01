import numpy as np

from matrix_trinity.torsional_bath import (
    constrained_bath_frame,
    constraint_preserving_second_derivative,
    path_orthogonal_bath_frame,
    solve_torsion_one_bath,
    solve_torsion_many_bath,
    solve_torsion_three_bath,
    solve_torsion_two_bath,
    torsional_bath_metric,
    transport_bath_frame,
)
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr
from matrix_gf.harmonic import CM_PER_HARTREE
from benchmarks.trinity_esalci_glycine_d3bj.torsion_two_bath_moving import periodic_transport
from benchmarks.trinity_esalci_glycine_d3bj.torsion_four_bath_moving import (
    _periodic_transport as periodic_transport_four,
)


def test_five_coordinate_solver_recovers_four_oscillators_and_rotor():
    count, quadrature = 8, 4
    frequencies = (200.0, 300.0, 400.0, 500.0)
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    axes = [nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
            for omega in frequencies]
    grids = np.meshgrid(*axes, indexing="ij")
    potential = np.broadcast_to(sum(
        0.5 * AMU_TO_ELECTRON_MASS * omega**2 / CM_PER_HARTREE * grid**2
        for omega, grid in zip(frequencies, grids, strict=True)),
        (count,) + (quadrature,) * 4)
    metric = np.broadcast_to(
        np.diag((10.0, 1.0, 1.0, 1.0, 1.0)), potential.shape + (5, 5))
    solved = solve_torsion_many_bath(
        potential, metric, oscillator_frequencies_cm=frequencies,
        quadrature_count=quadrature, occupation_count=2, level_count=3)
    rotor = CM_PER_HARTREE / (20 * AMU_TO_ELECTRON_MASS)
    np.testing.assert_allclose(solved.energies_cm,
                               [700, 700 + rotor, 700 + rotor], atol=1e-7)


def test_many_bath_spectator_transition_response_is_gauge_invariant():
    count, quadrature, frequency = 16, 4, 400.0
    angles = 2 * np.pi * np.arange(count) / count
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q = nodes / np.sqrt(AMU_TO_ELECTRON_MASS * frequency / CM_PER_HARTREE)
    potential = (-200 * np.cos(angles)[:, None]
                 + 0.5 * AMU_TO_ELECTRON_MASS * frequency**2
                 / CM_PER_HARTREE * q[None, :]**2)
    metric = np.broadcast_to(np.diag((20.0, 1.0)),
                             potential.shape + (2, 2))
    dipole = np.zeros(potential.shape + (3,))
    dipole[..., 0] = np.sin(angles)[:, None]
    response = {
        "frequencies_cm": np.full((count, 1), 900.0),
        "mixed_metric": np.full((count, 1), 0.25),
        "dipole_gradient": np.broadcast_to([[[1.0, 0.0, 0.0]]], (count, 1, 3)),
    }
    first = solve_torsion_many_bath(
        potential, metric, oscillator_frequencies_cm=(frequency,),
        quadrature_count=quadrature, occupation_count=2,
        dipole_au=dipole, spectator_kinetic_response=response, level_count=2)
    flipped = dict(response, mixed_metric=-response["mixed_metric"],
                   dipole_gradient=-response["dipole_gradient"])
    second = solve_torsion_many_bath(
        potential, metric, oscillator_frequencies_cm=(frequency,),
        quadrature_count=quadrature, occupation_count=2,
        dipole_au=dipole, spectator_kinetic_response=flipped, level_count=2)
    np.testing.assert_allclose(first.ir_intensities_km_mol,
                               second.ir_intensities_km_mol, atol=1e-9)
    np.testing.assert_allclose(first.spectator_transition_corrections_au,
                               second.spectator_transition_corrections_au,
                               atol=1e-11)
    assert np.linalg.norm(first.spectator_transition_corrections_au[1]) > 0


def test_spectator_response_matches_explicit_oscillator_linear_limit():
    count, quadrature = 24, 4
    angles = 2 * np.pi * np.arange(count) / count
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    soft, high = 180.0, 500.0
    q_soft = nodes / np.sqrt(AMU_TO_ELECTRON_MASS * soft / CM_PER_HARTREE)
    q_high = nodes / np.sqrt(AMU_TO_ELECTRON_MASS * high / CM_PER_HARTREE)
    scale = 0.5 * AMU_TO_ELECTRON_MASS / CM_PER_HARTREE
    potential = (-200 * np.cos(angles)[:, None, None]
                 + scale * soft**2 * q_soft[None, :, None]**2
                 + scale * high**2 * q_high[None, None, :]**2)
    full_metric = np.broadcast_to(
        np.array([[20.0, 2.0, 0.5], [2.0, 1.0, 0.0], [0.5, 0.0, 1.0]]),
        potential.shape + (3, 3))
    dipole = np.zeros(potential.shape + (3,))
    dipole[..., 0] = np.sin(angles)[:, None, None]
    settings = dict(oscillator_frequencies_cm=(soft, high),
                    quadrature_count=quadrature, occupation_count=2,
                    level_count=2)
    bare = solve_torsion_many_bath(
        potential, full_metric, dipole_au=dipole, **settings)
    with_high_dipole = solve_torsion_many_bath(
        potential, full_metric,
        dipole_au=dipole + q_high[None, None, :, None]
        * np.array([1.0, 0.0, 0.0]), **settings)
    reduced_potential = (-200 * np.cos(angles)[:, None]
                         + scale * soft**2 * q_soft[None, :]**2)
    reduced_metric = np.broadcast_to(
        np.array([[20.0, 2.0], [2.0, 1.0]]),
        reduced_potential.shape + (2, 2))
    reduced_dipole = np.zeros(reduced_potential.shape + (3,))
    reduced_dipole[..., 0] = np.sin(angles)[:, None]
    response = {
        "frequencies_cm": np.full((count, 1), high),
        "mixed_metric": np.full((count, 1), 0.5),
        "dipole_gradient": np.broadcast_to([[[1.0, 0.0, 0.0]]], (count, 1, 3)),
    }
    reduced = solve_torsion_many_bath(
        reduced_potential, reduced_metric,
        oscillator_frequencies_cm=(soft,),
        quadrature_count=quadrature, occupation_count=2,
        dipole_au=reduced_dipole,
        spectator_kinetic_response=response, level_count=2)
    exact_ratio = ((with_high_dipole.transition_dipoles_au[1, 0]
                    - bare.transition_dipoles_au[1, 0])
                   / bare.transition_dipoles_au[1, 0])
    predicted_ratio = (reduced.spectator_transition_corrections_au[1, 0]
                       / (reduced.transition_dipoles_au[1, 0]
                          - reduced.spectator_transition_corrections_au[1, 0]))
    np.testing.assert_allclose(predicted_ratio, exact_ratio, rtol=0.01, atol=1e-6)


def test_four_mode_periodic_transport_closes_so4_holonomy():
    count = 32
    raw = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
    for j in range(count):
        angle = 2 * np.pi * j / count
        raw[j, :2, :2] = [[np.cos(angle), -np.sin(angle)],
                          [np.sin(angle), np.cos(angle)]]
    raw[10:20, :, [0, 1]] = raw[10:20, :, [1, 0]]
    aligned, diagnostic = periodic_transport_four(raw)
    np.testing.assert_allclose(aligned[0], np.eye(4), atol=1e-12)
    assert diagnostic["minimum_neighbor_subspace_overlap"] > 1 - 1e-12
    assert diagnostic["seam_frame_distance"] < 0.2


def test_four_coordinate_solver_recovers_separable_rotor_and_three_oscillators():
    count, quadrature, frequencies = 12, 6, (200.0, 300.0, 400.0)
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q = [nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
         for omega in frequencies]
    k = [AMU_TO_ELECTRON_MASS * omega**2 / CM_PER_HARTREE
         for omega in frequencies]
    potential = np.broadcast_to(
        0.5 * k[0] * q[0][None, :, None, None]**2
        + 0.5 * k[1] * q[1][None, None, :, None]**2
        + 0.5 * k[2] * q[2][None, None, None, :]**2,
        (count, quadrature, quadrature, quadrature),
    )
    metric = np.broadcast_to(np.eye(4), potential.shape + (4, 4))
    dipole = np.zeros(potential.shape + (3,))
    dipole[..., 0] = np.cos(2 * np.pi * np.arange(count) / count)[:, None, None, None]
    solved = solve_torsion_three_bath(
        potential, metric, oscillator_frequencies_cm=frequencies,
        quadrature_count=quadrature, occupation_count=2, level_count=4,
        dipole_au=dipole,
    )
    rotor = CM_PER_HARTREE / (2 * AMU_TO_ELECTRON_MASS)
    np.testing.assert_allclose(solved.energies_cm,
                               [450, 450 + rotor, 450 + rotor, 650], atol=1e-7)
    from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
    np.testing.assert_allclose(sum(solved.ir_intensities_km_mol[1:3]),
                               IR_TRANSITION_FACTOR * rotor / 2, rtol=1e-7)


def test_four_coordinate_solver_retains_moving_pair_connection():
    count, quadrature, frequencies = 12, 6, (200.0, 300.0, 300.0)
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q = [nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
         for omega in frequencies]
    k = [AMU_TO_ELECTRON_MASS * omega**2 / CM_PER_HARTREE
         for omega in frequencies]
    potential = np.broadcast_to(
        0.5 * k[0] * q[0][None, :, None, None]**2
        + 0.5 * k[1] * q[1][None, None, :, None]**2
        + 0.5 * k[2] * q[2][None, None, None, :]**2,
        (count, quadrature, quadrature, quadrature),
    )
    inertia = 5.0
    metric = np.broadcast_to(
        np.diag((inertia, 1.0, 1.0, 1.0)), potential.shape + (4, 4),
    ).copy()
    bath_one = q[1][None, None, :, None]
    bath_two = q[2][None, None, None, :]
    metric[..., 0, 0] = inertia + bath_one**2 + bath_two**2
    metric[..., 0, 2] = -bath_two
    metric[..., 2, 0] = -bath_two
    metric[..., 0, 3] = bath_one
    metric[..., 3, 0] = bath_one
    solved = solve_torsion_three_bath(
        potential, metric, oscillator_frequencies_cm=frequencies,
        quadrature_count=quadrature, occupation_count=2, level_count=3,
    )
    rotor = CM_PER_HARTREE / (2 * AMU_TO_ELECTRON_MASS * inertia)
    np.testing.assert_allclose(solved.energies_cm,
                               [400, 400 + rotor, 400 + rotor], atol=1e-7)


def test_two_mode_transport_removes_crossings_and_closes_gauge():
    count = 64
    angle = 2 * np.pi * np.arange(count) / count
    raw = np.zeros((count, 3, 2))
    for j, phi in enumerate(angle):
        rotation = np.array([[np.cos(phi), -np.sin(phi)],
                             [np.sin(phi), np.cos(phi)]])
        raw[j, :2] = rotation
    raw[23:42] = raw[23:42, :, ::-1]
    raw[31:50, :, 0] *= -1
    aligned, diagnostic = periodic_transport(raw)
    np.testing.assert_allclose(aligned[:, 2], 0, atol=1e-12)
    np.testing.assert_allclose(aligned[0], np.eye(3, 2), atol=1e-12)
    assert diagnostic["minimum_neighbor_subspace_overlap"] > 1 - 1e-12
    assert diagnostic["seam_frame_distance"] < 1e-10


def test_three_coordinate_solver_recovers_two_oscillators_and_free_rotor():
    count, quadrature, frequencies = 12, 8, (300.0, 400.0)
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q = [nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
         for omega in frequencies]
    k = [AMU_TO_ELECTRON_MASS * omega**2 / CM_PER_HARTREE
         for omega in frequencies]
    potential = np.broadcast_to(
        0.5 * k[0] * q[0][None, :, None]**2
        + 0.5 * k[1] * q[1][None, None, :]**2,
        (count, quadrature, quadrature),
    ).copy()
    metric = np.broadcast_to(np.eye(3), potential.shape + (3, 3)).copy()
    solved = solve_torsion_two_bath(
        potential, metric, oscillator_frequencies_cm=frequencies,
        quadrature_count=quadrature, occupation_count=3, level_count=4,
    )
    rotor = CM_PER_HARTREE / (2 * AMU_TO_ELECTRON_MASS)
    np.testing.assert_allclose(solved.energies_cm,
                               [350, 350 + rotor, 350 + rotor, 350 + 4 * rotor],
                               atol=1e-7)


def test_three_coordinate_solver_is_invariant_to_bath_swap():
    count, quadrature, frequencies = 12, 8, (300.0, 400.0)
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q = [nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
         for omega in frequencies]
    k = [AMU_TO_ELECTRON_MASS * omega**2 / CM_PER_HARTREE
         for omega in frequencies]
    potential = np.broadcast_to(
        0.5 * k[0] * q[0][None, :, None]**2
        + 0.5 * k[1] * q[1][None, None, :]**2,
        (count, quadrature, quadrature),
    ).copy()
    metric = np.broadcast_to(
        np.array([[2.0, 0.15, -0.2], [0.15, 1.0, 0.05], [-0.2, 0.05, 1.1]]),
        potential.shape + (3, 3),
    ).copy()
    first = solve_torsion_two_bath(
        potential, metric, oscillator_frequencies_cm=frequencies,
        quadrature_count=quadrature, occupation_count=3, level_count=4,
    )
    permutation = [0, 2, 1]
    swapped = solve_torsion_two_bath(
        potential.swapaxes(1, 2),
        metric.swapaxes(1, 2)[..., permutation, :][..., :, permutation],
        oscillator_frequencies_cm=frequencies[::-1],
        quadrature_count=quadrature, occupation_count=3, level_count=4,
    )
    np.testing.assert_allclose(first.energies_cm, swapped.energies_cm, atol=1e-7)


def test_three_coordinate_moving_frame_preserves_rotor_degeneracy():
    count, quadrature, omega, inertia = 16, 10, 250.0, 5.0
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q = nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
    first, second = np.meshgrid(q, q, indexing="ij")
    stiffness = AMU_TO_ELECTRON_MASS * omega**2 / CM_PER_HARTREE
    potential = np.broadcast_to(
        0.5 * stiffness * (first**2 + second**2),
        (count, quadrature, quadrature),
    )
    metric = np.broadcast_to(
        np.diag((inertia, 1.0, 1.0)), potential.shape + (3, 3),
    ).copy()
    # An exactly rotating two-dimensional frame: J_phi = Jq and the
    # torsion--bath entries encode its derivative connection.
    metric[..., 0, 0] = inertia + first**2 + second**2
    metric[..., 0, 1] = -second
    metric[..., 1, 0] = -second
    metric[..., 0, 2] = first
    metric[..., 2, 0] = first
    solved = solve_torsion_two_bath(
        potential, metric, oscillator_frequencies_cm=(omega, omega),
        quadrature_count=quadrature, occupation_count=4, level_count=5,
    )
    rotor = CM_PER_HARTREE / (2 * AMU_TO_ELECTRON_MASS * inertia)
    np.testing.assert_allclose(solved.energies_cm[:3],
                               [omega, omega + rotor, omega + rotor], atol=1e-7)


def test_transverse_frame_and_full_mixed_metric():
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                    [0.2, 1.1, 0.0], [0.1, 0.3, 1.2]])
    masses = np.array([12.0, 1.0, 16.0, 14.0])
    raw = np.arange(1.0, 13.0)
    seed = constrained_bath_frame(xyz, masses, raw)
    # Project an arbitrary gradient into the rigid-free space exactly.
    gradient = (seed.constraint_normal * np.repeat(np.sqrt(masses), 3))
    frame = constrained_bath_frame(xyz, masses, gradient)
    tangent_weighted = frame.constraint_normal + 0.4 * frame.basis[:, 0]
    tangent_weighted /= np.dot(gradient / np.repeat(np.sqrt(masses), 3),
                               tangent_weighted)
    tangent = tangent_weighted / np.repeat(np.sqrt(masses), 3)
    metric = torsional_bath_metric(frame, tangent, masses, gradient)
    assert frame.basis.shape == (12, 5)
    np.testing.assert_allclose(frame.basis.T @ frame.basis, np.eye(5), atol=1e-12)
    np.testing.assert_allclose(frame.basis.T @ frame.constraint_normal, 0, atol=1e-12)
    np.testing.assert_allclose(metric.covariant @ metric.contravariant,
                               np.eye(6), atol=1e-12)
    np.testing.assert_allclose(metric.normal_inertia_amu_bohr2,
                               1.0 / np.dot(gradient / np.repeat(np.sqrt(masses), 3),
                                            gradient / np.repeat(np.sqrt(masses), 3)),
                               atol=1e-12)
    assert np.linalg.norm(metric.mixed_amu_sqrt_bohr) > 0


def test_parallel_transport_removes_arbitrary_bath_gauge():
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                    [0.2, 1.1, 0.0], [0.1, 0.3, 1.2]])
    masses = np.array([12.0, 1.0, 16.0, 14.0])
    frame = constrained_bath_frame(xyz, masses, np.arange(1.0, 13.0))
    rng = np.random.default_rng(123)
    rotation, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    rotated = type(frame)(frame.basis @ rotation, frame.constraint_normal)
    aligned = transport_bath_frame(frame, rotated)
    np.testing.assert_allclose(aligned.basis, frame.basis, atol=1e-12)


def test_path_orthogonal_chart_has_zero_mixed_metric_at_origin():
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                    [0.2, 1.1, 0.0], [0.1, 0.3, 1.2]])
    masses = np.array([12.0, 1.0, 16.0, 14.0])
    seed = constrained_bath_frame(xyz, masses, np.arange(1.0, 13.0))
    gradient = seed.constraint_normal * np.repeat(np.sqrt(masses), 3)
    weighted_tangent = seed.constraint_normal + 0.4 * seed.basis[:, 0]
    weighted_tangent /= np.dot(gradient / np.repeat(np.sqrt(masses), 3),
                               weighted_tangent)
    tangent = weighted_tangent / np.repeat(np.sqrt(masses), 3)
    chart = path_orthogonal_bath_frame(xyz, masses, tangent)
    metric = torsional_bath_metric(chart, tangent, masses, gradient)
    np.testing.assert_allclose(metric.mixed_amu_sqrt_bohr, 0, atol=1e-12)
    np.testing.assert_allclose(metric.normal_inertia_amu_bohr2,
                               metric.path_inertia_amu_bohr2, atol=1e-12)


def test_quadratic_chart_reproduces_constrained_lagrangian_hessian():
    masses = np.array([12.0, 16.0, 1.0, 14.0])
    mass = np.repeat(masses, 3)
    rng = np.random.default_rng(4)
    gradient = rng.normal(size=12)
    displacement = rng.normal(size=12)
    displacement -= gradient * (gradient @ displacement) / (gradient @ gradient)
    constraint_hessian = rng.normal(size=(12, 12))
    constraint_hessian += constraint_hessian.T
    physical_hessian = rng.normal(size=(12, 12))
    physical_hessian += physical_hessian.T
    multiplier = 0.35
    second = constraint_preserving_second_derivative(
        masses, gradient, constraint_hessian, displacement,
    )
    np.testing.assert_allclose(
        gradient @ second + displacement @ constraint_hessian @ displacement,
        0, atol=1e-12,
    )
    np.testing.assert_allclose(
        displacement @ physical_hessian @ displacement
        + multiplier * gradient @ second,
        displacement @ (physical_hessian - multiplier * constraint_hessian)
        @ displacement, atol=1e-12,
    )
    np.testing.assert_allclose(
        second * mass / gradient,
        np.full(12, second[0] * mass[0] / gradient[0]), atol=1e-12,
    )


def test_two_coordinate_solver_recovers_separable_free_rotor_and_oscillator():
    count, quadrature, omega, inertia = 16, 14, 300.0, 1.0
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    alpha = AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE
    q = nodes / np.sqrt(alpha)
    force_constant = AMU_TO_ELECTRON_MASS * omega**2 / CM_PER_HARTREE
    potential = np.broadcast_to(0.5 * force_constant * q**2,
                                (count, quadrature)).copy()
    metric = np.zeros((count, quadrature, 2, 2))
    metric[..., 0, 0] = inertia
    metric[..., 1, 1] = 1.0
    result = solve_torsion_one_bath(
        potential, metric, oscillator_frequency_cm=omega,
        quadrature_count=quadrature, occupation_count=4, level_count=8,
    )
    rotor = CM_PER_HARTREE / (2 * AMU_TO_ELECTRON_MASS * inertia)
    expected = np.sort([150.0, 150.0 + rotor, 150.0 + rotor,
                        150.0 + 4 * rotor, 150.0 + 4 * rotor,
                        450.0, 450.0 + rotor, 450.0 + rotor])
    np.testing.assert_allclose(result.energies_cm, expected, atol=1e-8)


def test_two_coordinate_solver_is_invariant_to_bath_axis_reversal():
    count, quadrature, omega = 12, 16, 250.0
    phi = 2 * np.pi * np.arange(count) / count
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q = nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
    stiffness = AMU_TO_ELECTRON_MASS * omega**2 / CM_PER_HARTREE
    force = 5.0 * np.cos(phi)
    potential = 0.5 * stiffness * q[None, :]**2 + force[:, None] * q[None, :]
    metric = np.zeros((count, quadrature, 2, 2))
    metric[..., 0, 0] = 2.0
    metric[..., 1, 1] = 1.0
    metric[..., 0, 1] = 0.2
    metric[..., 1, 0] = 0.2
    first = solve_torsion_one_bath(
        potential, metric, oscillator_frequency_cm=omega,
        quadrature_count=quadrature, occupation_count=5, level_count=8,
    )
    flipped = metric.copy()
    flipped[..., 0, 1] *= -1
    flipped[..., 1, 0] *= -1
    second = solve_torsion_one_bath(
        0.5 * stiffness * q[None, :]**2 - force[:, None] * q[None, :],
        flipped, oscillator_frequency_cm=omega,
        quadrature_count=quadrature, occupation_count=5, level_count=8,
    )
    np.testing.assert_allclose(first.energies_cm, second.energies_cm, atol=1e-8)


def test_separable_variable_inertia_reduces_to_one_dimensional_dvr():
    count, quadrature, omega = 24, 16, 350.0
    angle = 2 * np.pi * np.arange(count) / count
    inertia = 8.0 * (1 + 0.2 * np.cos(angle))
    rotor_potential = 40.0 * (1 - np.cos(angle))
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q = nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
    stiffness = AMU_TO_ELECTRON_MASS * omega**2 / CM_PER_HARTREE
    potential = rotor_potential[:, None] + 0.5 * stiffness * q[None, :]**2
    metric = np.zeros((count, quadrature, 2, 2))
    metric[..., 0, 0] = inertia[:, None]
    metric[..., 1, 1] = 1.0
    coupled = solve_torsion_one_bath(
        potential, metric, oscillator_frequency_cm=omega,
        quadrature_count=quadrature, occupation_count=4, level_count=5,
    )
    one_dimensional = solve_periodic_torsion_dvr(rotor_potential, inertia,
                                                 level_count=5)
    np.testing.assert_allclose(coupled.energies_cm,
                               one_dimensional.energies_cm + omega / 2, atol=1e-7)
