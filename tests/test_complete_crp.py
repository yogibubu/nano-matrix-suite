"""Independent channel sums and rejection gates for complete resolved CRPs."""
from copy import deepcopy
import hashlib
import json
import numpy as np
import pytest
from matrix_kinetics.complete_crp import assemble_complete_crp
from matrix_kinetics.advanced_tunneling import rates_from_cumulative_probability, HC_OVER_KB_CM_K
from matrix_kinetics.master_equation.molecular_inputs import ResolvedMicrocanonicalFlux


def evidence(owner):
    return {'owner': owner, 'sha256': hashlib.sha256(owner.encode()).hexdigest()}


def request():
    e = np.arange(0., 2001.)
    # Two unequal transmission channels, both exactly zero at closed threshold.
    sam = np.where(e >= 10, 1 - np.exp(-(e-10)/20), 0.)
    sam += np.where(e >= 50, .5*(1-np.exp(-(e-50)/30)), 0.)
    # Independent direct sum over joint LAM states and K/M rotor states.
    rows = []
    for rotor in ([0.], [3., 8., 12.]):
        row = np.zeros_like(e)
        for r in rotor:
            for l, g in [(2., 1.), (9., 2.)]:
                row += 2 * (1 if rotor == [0.] else 3) * g * np.interp(e-l-r, e, sam, left=0)
        rows.append(row)
    q = [0., 1.]; T = [50., 100.]
    rates = rates_from_cumulative_probability(e, np.sum(rows, axis=0),
        temperatures_K=T, log_reactant_partition=q)['rates_s1']
    cert = dict.fromkeys(('reactive_mode_excluded','metric_terms_included','zpe_counted_once',
        'occupation_domain_complete','regularization_qualified','action_domain_qualified',
        'channel_exclusions_quantified'), True)
    cert['statistics'] = 'exact_enumeration'
    return dict(schema='matrix.kinetics.complete_crp.request.v1',
        energy_reference='absolute-reactant-ground',basis_id='ESALC-I:test',
        bound_mode_ids=['stretch','torsion'],
        sam=dict(energy_reference='absolute-reactant-ground',basis_id='ESALC-I:test',
            method='sctst', evidence=evidence('Miller'), qualification=cert,
            already_included_sectors=['SAM'], path_degeneracy_included=False, energy_cm=e.tolist(),crp=sam.tolist(),
            physical_open_threshold_cm=10.,mode_ids=['stretch']),
        lam=[dict(mode_ids=['torsion'],excitation_cm=[0.,7.],weights=[1.,2.],
            zero_point_cm=2.,fit_protocol='dvr-sparse-analytic-fit.v1',validated=True,
            evidence=evidence('DVR'))],
        rotation=dict(evidence=evidence('LOCK'), weights_include_m_degeneracy=True,
            symmetry_and_spin_included=True,blocks=[
                dict(j=0.,excitation_cm=[0.],weights=[1.]),
                dict(j=1.,excitation_cm=[3.,8.,12.],weights=[3.,3.,3.])]),
        path_degeneracy=2., validation=dict(evidence=evidence('independent channel integral'),
            temperatures_K=T,log_reactant_partition=q,independent_rates=rates.tolist(),
            relative_tolerance=.01,**{k:[0.,0.] for k in (
                'omitted_occupation_relative_bound','omitted_spectrum_relative_bound',
                'energy_tail_relative_bound','j_tail_relative_bound','grid_refinement_relative_error','sampling_relative_standard_error')}))


def test_matches_independent_state_sum_and_resolved_handoff():
    r = request(); out = assemble_complete_crp(r)
    np.testing.assert_allclose(out['canonical_rates'], r['validation']['independent_rates'], rtol=1e-12)
    f = ResolvedMicrocanonicalFlux(out['energy_cm'],out['j'],out['crp'],
        out['energy_reference'],out['included_sectors'],out['provenance'])
    assert f.size == 4002
    assert set(f.j) == {0.,1.}
    assert out['provenance']['j_degeneracy_applied_by_assembler'] is False
    assert out['qualified']


@pytest.mark.parametrize('change', ['duplicate','missing','normalization','closure','tail',
    'threshold','canonical','continuation','wl','basis','double_rotation','nan'])
def test_rejects_incomplete_or_inconsistent_inputs(change):
    r = request()
    if change == 'duplicate': r['lam'][0]['mode_ids'] = ['stretch']
    if change == 'missing': r['bound_mode_ids'].append('missing-bend')
    if change == 'normalization': r['rotation']['weights_include_m_degeneracy'] = False
    if change == 'closure': r['validation']['independent_rates'][0] *= 2
    if change == 'tail': r['validation']['energy_tail_relative_bound'][0] = .2
    if change == 'threshold': r['sam']['crp'][0] = .1
    if change == 'canonical': r['sam'].pop('crp')
    if change == 'continuation': r['sam']['method'] = 'sctst_sct_continuation'
    if change == 'wl': r['sam']['qualification']['statistics'] = 'frozen_parallel_wang_landau'
    if change == 'basis': r['sam']['basis_id'] = 'other'
    if change == 'double_rotation': r['sam']['already_included_sectors'].append('rotation')
    if change == 'nan': r['validation']['relative_tolerance'] = float('nan')
    with pytest.raises((ValueError, KeyError)):
        assemble_complete_crp(r)


def test_fingerprint_and_input_immutability(tmp_path):
    from matrix_kinetics.complete_crp import run_complete_crp_request
    r = request(); before = deepcopy(r)
    p = tmp_path/'request.json'; p.write_text(json.dumps(r))
    out = run_complete_crp_request(p)
    assert out['request_sha256'] == assemble_complete_crp(r)['request_sha256']
    assert r == before
    changed = deepcopy(r); changed['sam']['evidence'] = evidence('another calculation')
    assert assemble_complete_crp(changed)['request_sha256'] != out['request_sha256']


def test_absolute_origin_invariance():
    r = request(); out = assemble_complete_crp(r)
    shift = -125.
    r['sam']['energy_cm'] = (np.array(r['sam']['energy_cm'])+shift).tolist()
    r['sam']['physical_open_threshold_cm'] += shift
    r['validation']['log_reactant_partition'] = (np.array(r['validation']['log_reactant_partition'])-
        HC_OVER_KB_CM_K*shift/np.array(r['validation']['temperatures_K'])).tolist()
    shifted = assemble_complete_crp(r)
    np.testing.assert_allclose(shifted['canonical_rates'], out['canonical_rates'], rtol=1e-12)
    np.testing.assert_array_equal(shifted['crp'], out['crp'])


def test_installed_scientific_lock_is_enforced(monkeypatch):
    from matrix_kinetics.complete_crp import verify_complete_crp_lock
    from pathlib import Path
    lock = verify_complete_crp_lock()
    assert 'matrix_rovib.statistical_convolution' in lock['modules']
    original = Path.read_bytes
    def changed(path):
        raw = original(path)
        return raw+b'changed' if path.name == 'statistical_convolution.py' else raw
    monkeypatch.setattr(Path, 'read_bytes', changed)
    with pytest.raises(RuntimeError, match='scientific owner differs'):
        verify_complete_crp_lock()


def test_real_keymaker_dispatch_and_failed_closure(tmp_path, capsys):
    from matrix_core import load_keymaker_protocol_library
    from matrix_gui.keymaker_cli import run
    library = load_keymaker_protocol_library()
    protocol = library.resolve_action('prediction_assignment','kinetics.complete_crp')
    assert protocol.protocol_id == 'kinetics-complete-crp.v1'
    r = request(); path = tmp_path/'crp.json'; path.write_text(json.dumps(r))
    assert run(['--kinetics-complete-crp', str(path)]) == 0
    assert json.loads(capsys.readouterr().out)['qualified']
    r['validation']['independent_rates'][0] *= 2
    path.write_text(json.dumps(r))
    assert run(['--kinetics-complete-crp', str(path)]) == 1
    assert 'closure failed' in capsys.readouterr().out


def test_rejects_missing_J_and_missing_LAM_ground():
    r = request(); r['rotation']['blocks'][1]['j'] = 2.
    with pytest.raises(ValueError, match='consecutive J'):
        assemble_complete_crp(r)
    r = request(); r['lam'][0]['excitation_cm'] = [1., 8.]
    with pytest.raises(ValueError, match='ground level'):
        assemble_complete_crp(r)


def test_combined_error_budget_is_enforced():
    r = request()
    r['validation']['energy_tail_relative_bound'] = [.006, .006]
    r['validation']['omitted_spectrum_relative_bound'] = [.006, .006]
    with pytest.raises(ValueError, match='combined convergence'):
        assemble_complete_crp(r)


def test_fractional_spectral_levels_match_direct_interpolation():
    r = request()
    r['lam'][0]['excitation_cm'] = [0., 7.3]
    r['lam'][0]['zero_point_cm'] = 2.4
    e = np.array(r['sam']['energy_cm']); sam = np.array(r['sam']['crp'])
    total = np.zeros_like(e)
    for block in r['rotation']['blocks']:
        for rotor, rg in zip(block['excitation_cm'], block['weights']):
            for level, g in [(2.4, 1.), (9.7, 2.)]:
                total += 2*rg*g*np.interp(e-level-rotor,e,sam,left=0.)
    r['validation']['independent_rates'] = rates_from_cumulative_probability(e,total,
        temperatures_K=r['validation']['temperatures_K'],
        log_reactant_partition=r['validation']['log_reactant_partition'])['rates_s1'].tolist()
    out = assemble_complete_crp(r)
    np.testing.assert_allclose(out['total_crp'], total, rtol=1e-13, atol=1e-13)
