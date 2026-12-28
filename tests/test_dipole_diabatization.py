"""Independent two-state models test signed electronic/operator transport."""
import numpy as np
import pytest
from matrix_trinity.dipole_diabatization import (
    dipole_quasidiabatic_pair, quasidiabatize_series, fit_local_lvc,
    align_transition_frame, read_gaussian_transition_frame)


def known_pair(q):
    hd = np.array([[10000+20*q, 70*q], [70*q, 12000-30*q]])
    md = np.array([[.4+.01*q, 0., 0.], [0., 1.-.02*q, 0.]])
    e, v = np.linalg.eigh(hd)
    return hd, md, e, v.T @ md


def test_recovers_signed_coupling_and_optical_moments_through_zero():
    qs = np.linspace(-1, 1, 11)
    source = [known_pair(q) for q in qs]
    result = quasidiabatize_series([s[2] for s in source], [s[3] for s in source],
        anchor_dipoles=source[0][1], continuity="sequential")
    np.testing.assert_allclose(result["hamiltonian"], [s[0] for s in source], atol=1e-10)
    np.testing.assert_allclose(result["transition_dipoles"], [s[1] for s in source], atol=1e-13)
    assert result["signed_coupling"][0] < 0 < result["signed_coupling"][-1]
    assert max(result["reconstruction_error"]) < 1e-10


def test_arbitrary_adiabatic_phases_root_swaps_and_spatial_rotations():
    hd, md, e, mu = known_pair(.7)
    for electronic in [np.diag([-1., 1.]), np.array([[0., -1.], [1., 0.]])]:
        rot = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
        result = dipole_quasidiabatic_pair(np.diag(electronic @ np.diag(e) @ electronic.T),
            electronic @ mu @ rot, anchor_dipoles=md @ rot)
        np.testing.assert_allclose(result["hamiltonian"], hd, atol=1e-10)
        np.testing.assert_allclose(result["transition_dipoles"], md @ rot, atol=1e-13)


def test_frequency_resolved_optical_resolvent_is_basis_invariant():
    hd, md, e, mu = known_pair(-.8)
    result = dipole_quasidiabatic_pair(e, mu, anchor_dipoles=md)
    for frequency in [10000., 11000., 11900.]:
        z = frequency+100j
        old = mu.T @ np.linalg.solve(np.diag(e)-z*np.eye(2), mu)
        new = result["transition_dipoles"].T @ np.linalg.solve(
            result["hamiltonian"]-z*np.eye(2), result["transition_dipoles"])
        np.testing.assert_allclose(new, old, rtol=2e-13, atol=1e-15)


@pytest.mark.parametrize("mu", [np.zeros((2, 3)), np.array([[1., 0., 0.], [0., 1., 0.]]),
                                    np.array([[1., 0., 0.], [2., 0., 0.]])])
def test_dark_degenerate_or_rank_deficient_dipoles_fail(mu):
    with pytest.raises(ValueError, match="Gram"):
        dipole_quasidiabatic_pair([100., 200.], mu, anchor_dipoles=[[1, 0, 0], [0, 2, 0]])


def test_lvc_fit_has_independent_holdout_and_signed_derivatives():
    qs = np.array([-1., -.4, 0., .3, .7, 1.])
    data = [known_pair(q) for q in qs]
    fitted = fit_local_lvc(qs[:, None], [d[0] for d in data], [d[1] for d in data],
        reference_coordinates=[0.], training_indices=[0, 2, 5], validation_indices=[1, 3, 4],
        maximum_matrix_error_cm=1e-7, maximum_dipole_error_au=1e-10,
        coordinate_basis_id="analytic-Q", coordinate_units=["dimensionless"])
    assert fitted["qualified"]
    np.testing.assert_allclose(fitted["electronic_origin_cm"], [[10000, 0], [0, 12000]], atol=1e-10)
    np.testing.assert_allclose(fitted["linear_couplings_cm"][0], [[20, 70], [70, -30]], atol=1e-10)
    curved = np.array([d[0] for d in data])
    curved[:, 0, 1] += 100*qs**2
    curved[:, 1, 0] = curved[:, 0, 1]
    rejected = fit_local_lvc(qs[:, None], curved, [d[1] for d in data],
        reference_coordinates=[0.], training_indices=[0, 2, 5], validation_indices=[1, 3, 4],
        maximum_matrix_error_cm=1., maximum_dipole_error_au=1e-10,
        coordinate_basis_id="analytic-Q", coordinate_units=["dimensionless"])
    assert not rejected["qualified"]


def test_all_state_eckart_transport_reuses_common_atom_isotope_order():
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [.2, 1., 0.]])
    rot = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    mu = np.arange(12.).reshape(4, 3)
    reference = dict(atomic_numbers=[6, 1, 1], masses_amu=[12., 1., 1.],
                     coordinates_angstrom=xyz, transition_dipoles_au=mu)
    moved = dict(reference, coordinates_angstrom=xyz @ rot + [2., 3., 4.],
                 transition_dipoles_au=mu @ rot)
    result = align_transition_frame(moved, reference)
    np.testing.assert_allclose(result["transition_dipoles_au"], mu, atol=1e-13)
    np.testing.assert_allclose(result["coordinates_angstrom"], xyz, atol=1e-13)
    moved["masses_amu"] = [12., 2., 1.]
    with pytest.raises(ValueError, match="isotope"):
        align_transition_frame(moved, reference)


def test_sp_reader_uses_scf_energy_and_all_states_without_hessian(tmp_path):
    table = np.zeros((3, 16))
    table[:, 0] = [-9.9, -9.8, -9.7]
    table[:, 1:4] = np.eye(3)
    path = tmp_path/"sp.fchk"
    def array(name, kind, value):
        return f"{name} {kind} N= {len(value)}\n" + " ".join(map(str, value)) + "\n"
    text = "SP fixture\nSP\nSCF Energy R -10.0\nTotal Energy R -9.9\n"
    for name, kind, value in [("Atomic numbers", "I", [6, 1, 1]),
            ("Real atomic weights", "R", [12., 1., 1., 0., 0., 0., 0., 0., 0.]),
            ("Current cartesian coordinates", "R", list(range(9))),
            ("ETran scalars", "I", [3, 16, 1, 10, 1]),
            ("ETran state values", "R", table.ravel())]:
        text += array(name, kind, value)
    path.write_text(text)
    frame = read_gaussian_transition_frame(path)
    from matrix_gf.harmonic import CM_PER_HARTREE
    np.testing.assert_allclose(frame["excitation_energies_cm"], np.array([.1, .2, .3])*CM_PER_HARTREE)
    np.testing.assert_array_equal(frame["transition_dipoles_au"], np.eye(3))
    assert frame["method_status"].startswith("qualify")


def test_qualified_field_reaches_existing_coupled_thermal_owner_with_exact_strength_sum():
    from matrix_trinity.dipole_diabatization import coupled_reference_from_local_lvc
    from matrix_trinity.solution_pmm import transition_lines
    from tests.test_coupled_vibronic import fixture, absorption
    initial, hn, qops, _, _, _, metadata = fixture()
    qs = np.array([-1., -.4, 0., .3, .7, 1.])
    data = [known_pair(q) for q in qs]
    fit = fit_local_lvc(qs[:, None], [d[0] for d in data], [d[1] for d in data],
        reference_coordinates=[0.], training_indices=[0, 2, 5], validation_indices=[1, 3, 4],
        maximum_matrix_error_cm=1e-7, maximum_dipole_error_au=1e-10,
        coordinate_basis_id="analytic-Q", coordinate_units=["dimensionless"])
    args = dict(coordinate_basis_id="analytic-Q", coordinate_units=["dimensionless"],
                electronic_labels=["model-Lb", "model-La"], nuclear_basis_id="shared-model",
                field_environment_id="env", field_geometry_id="ref", final_surface_metadata=metadata)
    ref = coupled_reference_from_local_lvc(fit, initial, hn, qops, np.eye(2), qops, **args)
    lines = transition_lines(ref, absorption(), temperature_K=0)
    assert sum(lines["strengths"]) == pytest.approx(.4**2+1.+(.01**2+.02**2)/2, abs=1e-12)
    fit["qualified"] = False
    with pytest.raises(ValueError, match="qualified"):
        coupled_reference_from_local_lvc(fit, initial, hn, qops, np.eye(2), qops, **args)
