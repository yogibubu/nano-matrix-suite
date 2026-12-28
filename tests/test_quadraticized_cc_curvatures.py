import numpy as np
import pytest
from matrix_core.protocol_library import load_keymaker_protocol_library
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.spectroscopic_sampling import quadraticized_map
from matrix_trinity.quadraticized_cc_curvatures import acquire_quadraticized_cc_curvatures


def test_quadraticized_cc_returns_physical_hessian_with_nonzero_force():
    mapping = quadraticized_map(
        ("morse", "gaussian", "periodic"), alphas=[1.2, 0.8, 1.0], periods=[0, 0, 2 * np.pi]
    )
    frequencies = np.array([3000.0, 1500.0, 1000.0])
    k = (frequencies / HESSIAN_EIGENVALUE_TO_CM) ** 2
    gradient = np.array([0.001, -0.002, 0.003])

    def energy(x, high):
        u = mapping.forward(x[0])
        return float(0.5 * (k * (1.02 if high else 1)) @ (u * u) + gradient @ u)

    cc_points = []

    def cc(x):
        cc_points.append(tuple(x[0]))
        return energy(x, True)

    result = acquire_quadraticized_cc_curvatures(
        coordinate_map=mapping,
        frequencies_cm=frequencies,
        masses_amu=[1.0],
        cartesian_tangents_bohr=np.eye(3)[:, None, :],
        geometry_at_q=lambda q: q[None, :],
        revdsd_energy_hartree=lambda x: energy(x, False),
        coupled_cluster_energy_hartree=cc,
        verify_cc_outer=True,
    )
    expected = k * 1.02
    expected[0] -= 1.2 * gradient[0]
    for i, row in enumerate(result["rows"]):
        assert row["curvature_hartree_per_q2"] == pytest.approx(expected[i], abs=2e-12)
        assert row["slope_hartree_per_q"] == pytest.approx(gradient[i], abs=2e-12)
        assert row["cc_richardson_curvature_hartree_per_q2"] == pytest.approx(
            expected[i], abs=2e-12
        )
        assert row["cartesian_projected_curvature_hartree_per_q2"] == pytest.approx(
            expected[i], abs=2e-12
        )
    assert result["physical_kinetic_operator_unchanged"]
    assert len(cc_points) == len(set(cc_points)) == 13
    assert all("physical_q_vector" in p and "sampling_u" in p for p in result["points"])
    assert len([p for p in result["points"] if p["level"] == "CC"]) == 13


def test_new_keymaker_protocols_are_registered_with_original_owner_retained():
    library = load_keymaker_protocol_library()
    assert (
        library.resolve("trinity-targeted-coordinate-sampling.v1").owner_api
        == "matrix_trinity.spectroscopic_sampling"
    )
    assert (
        library.resolve("trinity-curvilinear-cc-curvatures.v2").owner_api
        == "matrix_trinity.quadraticized_cc_curvatures"
    )
    assert (
        library.resolve("trinity-curvilinear-cc-curvatures.v1").owner_api
        == "matrix_trinity.curvilinear_cc_curvatures"
    )
