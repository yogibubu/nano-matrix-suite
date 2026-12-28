import numpy as np
import pytest

from matrix_trinity import acquire_curvilinear_cc_curvatures
from matrix_trinity.curvilinear_cc_curvatures import characteristic_length_bohr


def test_frequency_bands():
    assert [characteristic_length_bohr(x) for x in (-600, -800, 799, 800, 1500, 2800, 3500)] == [
        0.3, 2.0, 0.9, 2.0, 1.5, 3.0, 0.8,
    ]


def test_energy_only_projection_subtracts_the_nonstationary_path_term():
    calls = []

    def geometry(q):
        return np.array([[q[0] + 0.2 * q[0] ** 2, 0.0, 0.0]])

    def energy(x):
        calls.append(x.copy())
        q = 2 * x[0, 0] / (1 + np.sqrt(1 + 0.8 * x[0, 0]))
        return 0.1 * q**2 + 0.01 * q

    result = acquire_curvilinear_cc_curvatures(
        frequencies_cm=[2000.0], masses_amu=[1.0],
        cartesian_tangents_bohr=[[[1.0, 0.0, 0.0]]], geometry_at_q=geometry,
        revdsd_energy_hartree=energy, coupled_cluster_energy_hartree=energy,
    )
    row = result["rows"][0]
    assert row["curvature_hartree_per_q2"] == pytest.approx(0.2)
    assert row["cartesian_path_term_hartree_per_q2"] == pytest.approx(0.004)
    assert row["cartesian_projected_curvature_hartree_per_q2"] == pytest.approx(0.196)
    assert len(calls) == 8


@pytest.mark.parametrize("sign", [1, -1])
def test_curvilinear_geometry_adaptation_and_outer_shell(sign):
    calls = {"revDSD": [], "CC": []}

    def geometry(q):
        return np.array([[2 * q[0], q[0] ** 2, 0]])

    def energy(level, coordinates):
        q = coordinates[0, 0] / 2
        assert coordinates[0, 1] == pytest.approx(q**2)
        calls[level].append(q)
        quadratic = 0.5 if level == "revDSD" else sign
        return quadratic * coordinates[0, 1] + 100 * q**4 + 0.012 * q

    result = acquire_curvilinear_cc_curvatures(
        frequencies_cm=np.array([700.0]), masses_amu=np.array([4.0]),
        cartesian_tangents_bohr=np.array([[[2.0, 0, 0]]]), geometry_at_q=geometry,
        revdsd_energy_hartree=lambda xyz: energy("revDSD", xyz),
        coupled_cluster_energy_hartree=lambda xyz: energy("CC", xyz),
    )
    row = result["rows"][0]
    kappa = 4 * (700 / 5140.487143715055)**2
    expected_step = (12e-7 * row["selected_length_bohr"]**2 / kappa)**0.25
    assert row["tangent_step_bohr"] == pytest.approx(expected_step)
    assert row["selected_length_bohr"] < row["band_length_bohr"]
    assert row["tangent_step_bohr"] == 2 * row["inner_step_q"]
    assert row["curvature_hartree_per_q2"] == pytest.approx(2 * sign)
    assert row["slope_hartree_per_q"] == pytest.approx(0.012)
    assert row["correction_level"] == ("revDSD" if sign == 1 else "CC")
    assert len(calls["CC"]) == (3 if sign == 1 else 5)
    assert len(result["evidence_sha256"]) == 64


def test_fixed_step_link_hessians_reject_cc_energy(tmp_path):
    from matrix_link import acquire_modal_hessian, acquire_sonic_hessian
    from matrix_link.scan import QMBackendTerm, QMScanBackend, require_curvilinear_cc_curvature_route

    coupled_cluster = QMScanBackend(name="molpro", method="DF-CCSD(T)-F12c")
    for acquire in (acquire_modal_hessian, acquire_sonic_hessian):
        with pytest.raises(ValueError, match="frozen revDSD"):
            acquire(tmp_path / "unused.xyzin", run_dir=tmp_path, backend=coupled_cluster)
    composite = QMScanBackend(
        name="linear_composite", composite_terms=(QMBackendTerm("CC", 1.0, coupled_cluster),),
    )
    with pytest.raises(ValueError, match="curvilinear"):
        require_curvilinear_cc_curvature_route(composite, "energy")
    require_curvilinear_cc_curvature_route(coupled_cluster, "cartesian-gradient")
    require_curvilinear_cc_curvature_route(QMScanBackend(name="gaussian", route="revDSD"), "energy")


def test_composite_field_uses_acquired_slopes_and_curvatures():
    from matrix_core.protocol_library import load_keymaker_protocol_library
    from matrix_gf.harmonic import CM_PER_HARTREE
    from matrix_qm.normal_modes import HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity import assemble_curvilinear_cc_field
    from matrix_trinity.reference_consistent_composite import PROTOCOL_ID, REQUEST_SCHEMA, tensor_fingerprint

    source = [np.zeros((1,) * degree) for degree in range(5)]
    source[3][0, 0, 0] = 42
    protocol = load_keymaker_protocol_library().resolve(PROTOCOL_ID)
    request = dict(
        schema=REQUEST_SCHEMA, protocol_sha256=protocol.sha256,
        parent_tensor_sha256=tensor_fingerprint(source), update_id="new",
        applied_update_ids=[], experimental_data_used=False,
        reference_policy="retain_origin_and_all_linear_forces",
        reference=dict(
            geometry_sha256="1" * 64, coordinate_sha256="2" * 64, masses_sha256="3" * 64,
            atom_order=["H"], isotopologue="test", method="CCSD(T)", basis="test",
            triples_scaling="none", normalization="dimensionless_q_G0_diagonal_omega_ref_cm",
        ),
    )
    frequency = 1500.0
    tangent = HESSIAN_EIGENVALUE_TO_CM / np.sqrt(CM_PER_HARTREE * frequency)
    acquisition = dict(
        frequencies_cm=[frequency], masses_amu=[1.0], cartesian_tangents_bohr=[[[tangent, 0, 0]]],
        geometry_at_q=lambda q: [[tangent * q[0], 0, 0]],
        revdsd_energy_hartree=lambda x: 0.5 * (x[0, 0] / tangent)**2,
        coupled_cluster_energy_hartree=lambda x: (x[0, 0] / tangent)**2 + 0.01 * x[0, 0] / tangent,
    )
    field, receipt, evidence = assemble_curvilinear_cc_field(request, source, **acquisition)
    assert field[1][0] == pytest.approx(0.01 * CM_PER_HARTREE)
    assert field[2][0, 0] == pytest.approx(2 * CM_PER_HARTREE)
    assert field[3][0, 0, 0] == 42
    assert receipt["derivative_estimation"][0]["electronic_evidence_sha256"] == evidence["evidence_sha256"]
    acquisition["cartesian_tangents_bohr"] = [[[2 * tangent, 0, 0]]]
    with pytest.raises(ValueError, match="normalization"):
        assemble_curvilinear_cc_field(request, source, **acquisition)
