from dataclasses import replace

import numpy as np
import pytest

from matrix_apoc import (ElectronicState, DeltaSCFState, determinant_overlap,
                         follow_deltascf_state, match_deltascf_states, StateContinuityError)


def state(identifier=1, alpha=(1, 0, 0), beta=(1, 0, 0), coefficients=None):
    c = np.eye(3) if coefficients is None else coefficients
    w = ElectronicState(np.array([2]), np.zeros((1, 3)), np.eye(3),
                        (c, c), (np.array(alpha), np.array(beta)))
    return DeltaSCFState(identifier, w)


def test_tracks_excitation_after_energy_reordering_and_rejects_collapse():
    excited = state(alpha=(0, 1, 0))
    candidates = (state(1), state(2, alpha=(0, 1, 0)))
    selected, match = follow_deltascf_state(excited, candidates, np.eye(3))
    assert selected.state_id == 2
    assert match.overlap == pytest.approx(1)
    with pytest.raises(StateContinuityError):
        follow_deltascf_state(excited, (state(),), np.eye(3))


def test_preserves_spin_channels_when_total_density_is_identical():
    a = state(alpha=(0, 1, 0))
    b = state(alpha=(1, 0, 0), beta=(0, 1, 0))
    assert determinant_overlap(a, b, np.eye(3))[0] == 0


def test_cross_metric_covariance_and_phase():
    a = state(alpha=(0, 1, 0))
    q, _ = np.linalg.qr(np.array([[1., 2, 0], [0, 1, 2], [2, 0, 1]]))
    b = state(alpha=(0, 1, 0), coefficients=q.T)
    assert determinant_overlap(a, b, q)[0] == pytest.approx(1)
    c = np.eye(3); c[:, 1] *= -1
    assert determinant_overlap(a, state(alpha=(0, 1, 0), coefficients=c), np.eye(3)) == (1., -1.)


def test_restricted_closed_shell_equals_explicit_spin_state():
    a = state()
    restricted = replace(a.wavefunction, mo_coefficients=(np.eye(3),),
                         mo_occupations=(np.array([2, 0, 0]),))
    assert determinant_overlap(a, DeltaSCFState(2, restricted), np.eye(3))[0] == 1


def test_ambiguous_and_invalid_states():
    a = state(alpha=(0, 1, 0))
    with pytest.raises(StateContinuityError):
        follow_deltascf_state(a, (a, state(2, alpha=(0, 1, 0))), np.eye(3))
    with pytest.raises(ValueError, match="integer"):
        state(alpha=(.5, .5, 0))
    with pytest.raises(ValueError, match="cross-AO"):
        determinant_overlap(a, a, 2*np.eye(3))
    with pytest.raises(ValueError, match="unique"):
        match_deltascf_states((a,), (a, a), np.eye(3))


def test_occupied_rotation_invariance_and_one_to_one_assignment():
    c = np.eye(3); t = .41
    c[:2, :2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    w = ElectronicState(np.array([4]), np.zeros((1, 3)), np.eye(3),
                        (np.eye(3),), (np.array([2, 2, 0]),))
    a = DeltaSCFState(1, w)
    b = DeltaSCFState(2, replace(w, mo_coefficients=(c,)))
    assert determinant_overlap(a, b, np.eye(3))[0] == pytest.approx(1)
    refs = (state(1), state(2, alpha=(0, 1, 0)))
    matches = match_deltascf_states(refs, refs[::-1], np.eye(3))
    assert {(m.reference_state_id, m.candidate_state_id) for m in matches} == {(1, 1), (2, 2)}


def test_valence_core_metadata_preserves_physical_nuclear_charge():
    from matrix_apoc import DeterminantOrbitals
    w = DeterminantOrbitals(np.array([6]), np.zeros((1, 3)), np.eye(3),
                           (np.eye(3), np.eye(3)),
                           (np.array([1, 1, 0]), np.array([1, 1, 0])),
                           np.array([2]), model='spGFN2.test')
    a = DeltaSCFState(1, w)
    assert w.atomic_numbers[0] == 6
    assert determinant_overlap(a, a, np.eye(3))[0] == 1
    with pytest.raises(ValueError, match='electron count'):
        replace(w, core_electrons=np.array([0]))


def test_cli_deltascf_strict_rejects_collapse(tmp_path, monkeypatch, capsys):
    from matrix_apoc.cli import main
    excited = state(alpha=(0, 1, 0)).wavefunction
    ground = state().wavefunction
    states = {'excited.h5': excited, 'ground.h5': ground}
    monkeypatch.setattr('matrix_apoc.cli.read_electronic_state_trexio', lambda p:states[p.name])
    cross = tmp_path/'cross.npy'; np.save(cross, np.eye(3))
    args = ['state', 'track', 'excited.h5', 'ground.h5', '--mode', 'deltascf',
            '--cross-overlap', str(cross), '--strict']
    assert main(args) == 3
    assert '"continuous": false' in capsys.readouterr().out
    args[3] = 'excited.h5'
    assert main(args) == 0


def test_spin_adapted_singlet_tracks_coherent_determinant_sum(tmp_path,monkeypatch,capsys):
    from matrix_apoc import SpinAdaptedSinglet,singlet_csf_overlap
    from matrix_apoc.cli import main
    mixed=state(alpha=(0,1,0))
    csf=SpinAdaptedSinglet(1,mixed)
    assert singlet_csf_overlap(csf,csf,np.eye(3))[0] == 1
    assert np.max(np.abs(csf.spin_densities_ao[0]-csf.spin_densities_ao[1])) == 0
    monkeypatch.setattr('matrix_apoc.cli.read_electronic_state_trexio',lambda p:mixed.wavefunction)
    cross=tmp_path/'cross.npy';np.save(cross,np.eye(3))
    assert main(['state','track','a.h5','b.h5','--mode','roks','--cross-overlap',str(cross),'--strict']) == 0
    assert '"continuous": true' in capsys.readouterr().out
