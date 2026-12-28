import numpy as np
import pytest
from matrix_chem.permutation_inversion import PermutationInversionOperation as Operation
from matrix_smith.puckering_path_symmetry import analyze_puckering_circle
from matrix_smith.puckering_path_symmetry import fourier_profile_extrema


def test_five_ring_symmetry_changes_period_without_named_molecule():
    operations = [Operation(tuple((i+k)%5 for i in range(5))) for k in range(5)]
    result = analyze_puckering_circle(range(5), np.eye(2), operations, parity_invariant=True)
    assert result['symmetry_allowed_energy_period_deg'] == pytest.approx(36)
    broken = analyze_puckering_circle(range(5), np.eye(2), parity_invariant=True)
    assert broken['symmetry_allowed_energy_period_deg'] == pytest.approx(180)
    assert len(result['landmarks']) == 20  # ten envelopes and ten twists


def test_six_ring_generates_indexed_envelopes_and_does_not_invent_extrema():
    plane = np.array([[1., 0.], [0., 0.], [0., 1.]])
    reflection = Operation((0, 5, 4, 3, 2, 1), True)
    result = analyze_puckering_circle(range(6), plane, (reflection,), parity_invariant=True)
    assert result['cp_dimension'] == 3
    assert result['symmetry_allowed_energy_period_deg'] == 180
    assert result['symmetry_forced_stationary_seeds_deg'] == []
    envelopes = [x for x in result['landmarks'] if x['label'] == 'envelope' and x['on_selected_circle']]
    assert sorted(x['theta_deg'] for x in envelopes) == pytest.approx([54.7356103172, 125.2643896828, 234.7356103172, 305.2643896828])
    assert sorted({tuple(x['atoms_one_based']) for x in envelopes}) == [(1,), (4,)]


def test_homogeneous_six_ring_adds_symmetry_fixed_candidates():
    operations = [Operation(tuple((i+k)%6 for i in range(6))) for k in range(6)]
    plane = np.array([[1., 0.], [0., 0.], [0., 1.]])
    result = analyze_puckering_circle(range(6), plane, operations, parity_invariant=True)
    assert result['symmetry_allowed_energy_period_deg'] == pytest.approx(180)
    assert sorted(result['symmetry_forced_stationary_seeds_deg']) == pytest.approx([0, 90, 180, 270])


def test_other_size_uses_full_cp_dimension_and_invalid_plane_fails():
    plane = np.eye(4)[:, :2]
    result = analyze_puckering_circle(range(7), plane, parity_invariant=True)
    assert result['cp_dimension'] == 4
    assert len(result['landmarks']) == 14
    with pytest.raises(ValueError):
        analyze_puckering_circle(range(7), np.eye(2))


def test_fitted_extrema_are_found_without_manual_angular_brackets():
    extrema = fourier_profile_extrema([0., 1., 0.], period_deg=180.)
    assert [r['theta_deg'] for r in extrema] == pytest.approx([0, 90, 180, 270])
    assert [r['classification'].split()[0] for r in extrema] == ['maximum', 'minimum', 'maximum', 'minimum']
    rotated = fourier_profile_extrema([0., 0., 1.], period_deg=180.)
    assert [r['theta_deg'] for r in rotated] == pytest.approx([45, 135, 225, 315])
    with pytest.raises(ValueError):
        fourier_profile_extrema([1., 0., 0.], period_deg=180.)


def test_group_action_agrees_with_independent_cartesian_reindexing():
    from matrix_smith.ring_reconstruction import cremer_pople_cartesian_components, _cp_fourier_rows
    b = np.asarray(_cp_fourier_rows(6))
    plane = np.array([[1., 0.], [0., 0.], [0., 1.]])
    phase = 2*np.pi*np.arange(6)/6
    theta = .731
    xyz = np.column_stack((np.cos(phase), np.sin(phase), b.T@(plane@np.array([np.sin(theta), np.cos(theta)]))))
    q = cremer_pople_cartesian_components(xyz)
    initial_angle = np.arctan2(q[0], q[2])
    operations = [Operation((3, 4, 5, 0, 1, 2)), Operation((0, 5, 4, 3, 2, 1), True)]
    for op in operations:
        result = analyze_puckering_circle(range(6), plane, (op,))
        action = next(a for a in result['actions'] if a['ring_permutation_one_based'] == [i+1 for i in op.permutation] and a['inverted'] == op.inverted)
        transformed = cremer_pople_cartesian_components(op.apply(xyz))
        predicted = action['sign']*initial_angle+np.radians(action['shift_deg'])
        assert np.arctan2(np.sin(np.arctan2(transformed[0], transformed[2])-predicted),
                          np.cos(np.arctan2(transformed[0], transformed[2])-predicted)) == pytest.approx(0, abs=1e-10)


def test_scan_report_derives_plane_and_writes_records(tmp_path):
    from matrix_chem.geometry import MolecularGeometry
    from matrix_link.ring_scan_report import write_ring_scan_report
    from matrix_smith.gic_input import read_coordinate_input
    # A deliberately asymmetric labelled ring avoids introducing a model
    # symmetry in this file-output test. Parity is a separate Hamiltonian input.
    phase = 2*np.pi*np.arange(6)/6
    xyz = np.column_stack((1.5*np.cos(phase), 1.5*np.sin(phase), .2*(-1.)**np.arange(6)))
    file = tmp_path/'constraints'
    file.write_text('coordinates version 1\nring r = (1,2,3,4,5,6)\nring_scan r from chair via boat to chair_down amplitude 0.55 angstrom points 17\nend\n')
    actions = read_coordinate_input(file, 6)
    path = write_ring_scan_report(actions, ('O', 'C', 'N', 'C', 'S', 'C'), xyz, tmp_path, parity_invariant=True)
    assert 'energy period = 180.00000000' in path.read_text()
    import json
    report = json.loads((tmp_path/'ring-path-symmetry.json').read_text())[0]
    assert np.asarray(report['plane_sin_cos']) == pytest.approx(np.array([[1, 0], [0, 0], [0, 1]]))
    chair = next(x for x in report['landmarks'] if x['label'] == 'chair' and x['side'] == 1)
    assert chair['theta_deg'] == 0
