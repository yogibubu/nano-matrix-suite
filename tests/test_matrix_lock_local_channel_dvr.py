import numpy as np

from matrix_rovib import (
    LocalChannelDVRResult,
    LocalChannelFDComponents,
    coarsen_local_channel_components,
    local_channel_geometric_accounting,
    local_channel_rotational_eigensystem,
    local_channel_transitions,
    match_local_channel_transitions,
    reassemble_local_channel_metric,
    refine_scalar_local_channel_components,
)


def _problem(overlap=1.0):
    local = np.zeros((2, 2, 2))
    qlinks = np.broadcast_to(np.eye(2) * overlap, (1, 2, 2, 2)).copy()
    ulinks = np.broadcast_to(np.eye(2) * overlap, (2, 1, 2, 2)).copy()
    coordinates = (np.arange(4.0), np.arange(4.0))
    metric = np.zeros((4, 4, 2, 2))
    metric[..., 0, 0] = 3.0
    metric[..., 1, 1] = 5.0
    return LocalChannelFDComponents(local, qlinks, ulinks), coordinates, metric


def test_born_huang_defect_is_zero_for_complete_unitary_links():
    components, coordinates, metric = _problem()
    audit = local_channel_geometric_accounting(components, coordinates, metric)
    np.testing.assert_allclose(audit.born_huang_MHz, 0.0, atol=1e-14)
    assert audit.nonadiabatic_transport_included


def test_truncated_channel_born_huang_defect_is_positive_and_gauge_covariant():
    components, coordinates, metric = _problem(overlap=0.8)
    reference = local_channel_geometric_accounting(components, coordinates, metric)
    assert np.min(np.linalg.eigvalsh(reference.born_huang_MHz)) >= -1e-12
    rng = np.random.default_rng(20261017)
    unitaries = np.empty((2, 2, 2, 2), dtype=complex)
    for index in np.ndindex(2, 2):
        q, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        unitaries[index] = q
    qlinks = components.q_link_overlaps.astype(complex)
    ulinks = components.u_link_overlaps.astype(complex)
    for i in range(1):
        for j in range(2):
            qlinks[i, j] = (unitaries[i, j].conj().T @ qlinks[i, j]
                            @ unitaries[i + 1, j])
    for i in range(2):
        for j in range(1):
            ulinks[i, j] = (unitaries[i, j].conj().T @ ulinks[i, j]
                            @ unitaries[i, j + 1])
    gauged = LocalChannelFDComponents(components.local_energies_cm, qlinks, ulinks)
    transformed = local_channel_geometric_accounting(gauged, coordinates, metric)
    for index in np.ndindex(2, 2):
        expected = unitaries[index].conj().T @ reference.born_huang_MHz[index] @ unitaries[index]
        np.testing.assert_allclose(transformed.born_huang_MHz[index], expected, atol=1e-12)


def test_source_geometric_scalar_is_subtracted_before_reassembly():
    components, coordinates, metric = _problem()
    source = np.arange(16.0).reshape(4, 4)
    target = source + 7.5
    corrected = reassemble_local_channel_metric(
        components, coordinates, metric,
        geometric_potential_MHz=target,
        source_geometric_potential_MHz=source,
    )
    direct = reassemble_local_channel_metric(
        components, coordinates, metric,
        geometric_potential_MHz=np.full((4, 4), 7.5),
    )
    np.testing.assert_allclose(corrected.hamiltonian_cm.toarray(), direct.hamiltonian_cm.toarray())


def test_channel_grid_coarsening_composes_parallel_transport():
    channels = 2
    local = np.arange(5 * 5 * channels, dtype=float).reshape(5, 5, channels)
    qlinks = np.broadcast_to(np.diag((0.9, 0.8)), (4, 5, 2, 2)).copy()
    ulinks = np.broadcast_to(np.diag((0.7, 0.6)), (5, 4, 2, 2)).copy()
    coarse = coarsen_local_channel_components(
        LocalChannelFDComponents(local, qlinks, ulinks), 2,
    )
    np.testing.assert_array_equal(coarse.local_energies_cm, local[np.ix_(
        (1, 3), (1, 3), (0, 1),
    )])
    np.testing.assert_allclose(
        coarse.q_link_overlaps,
        np.broadcast_to(np.diag((0.9**2, 0.8**2)), coarse.q_link_overlaps.shape),
    )
    np.testing.assert_allclose(
        coarse.u_link_overlaps,
        np.broadcast_to(np.diag((0.7**2, 0.6**2)), coarse.u_link_overlaps.shape),
    )


def test_scalar_refinement_interpolates_principal_angle_density():
    q = np.linspace(-1.0, 1.0, 6)
    u = np.linspace(-0.6, 0.6, 6)
    local = (q[1:-1, None] ** 2 + u[None, 1:-1] ** 2)[..., None]
    qlinks = np.full((3, 4, 1, 1), np.cos(0.3 * (q[1] - q[0])))
    ulinks = np.full((4, 3, 1, 1), np.cos(0.2 * (u[1] - u[0])))
    qlinks = qlinks.astype(complex) * np.exp(0.7j)
    ulinks *= -1.0
    refined, grids = refine_scalar_local_channel_components(
        LocalChannelFDComponents(local, qlinks, ulinks), (q, u), 2,
    )
    assert refined.local_energies_cm.shape == (9, 9, 1)
    np.testing.assert_allclose(refined.q_link_overlaps, np.cos(0.3 * (grids[0][1] - grids[0][0])))
    np.testing.assert_allclose(refined.u_link_overlaps, np.cos(0.2 * (grids[1][1] - grids[1][0])))


def test_multichannel_rotational_eigenvectors_produce_dipole_catalog():
    result = LocalChannelDVRResult(np.array([0.0]), np.ones((1, 1)), np.zeros(1))
    linear = np.zeros((3, 1, 1))
    quadratic = np.zeros((3, 3, 1, 1))
    quadratic[:, :, 0, 0] = np.diag((10_000.0, 6_000.0, 4_000.0))
    blocks = tuple(
        local_channel_rotational_eigensystem(result, linear, quadratic, J)
        for J in (0, 1)
    )
    lines = local_channel_transitions(
        blocks, np.asarray([[[1.0, 0.5, 0.2]]]), temperature_K=10.0,
    )
    r_branch = [line for line in lines if line.lower_J == 0 and line.upper_J == 1]
    assert len(r_branch) == 3
    assert all(line.frequency_MHz > 0 and line.line_strength_D2 > 0 for line in lines)
    assert np.isclose(sum(line.line_strength_D2 for line in r_branch), 1.29)
    observations = tuple(
        {"frequency_MHz": line.frequency_MHz + shift,
         "lower_J": line.lower_J, "upper_J": line.upper_J}
        for line, shift in zip(r_branch, (0.01, -0.02, 0.03), strict=True)
    )
    matches = match_local_channel_transitions(
        lines, observations, maximum_residual_MHz=0.05,
    )
    assert len(matches) == 3
    np.testing.assert_allclose(
        [match.residual_MHz for match in matches], (-0.01, 0.02, -0.03), atol=1e-10,
    )
