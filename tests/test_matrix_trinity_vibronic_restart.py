"""Bounded, molecule-independent qualification of optical selection and restart."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_observables import harmonic_operator_spectrum
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti


def model(n=2):
    return HarmonicVibronicModel(np.linspace(300., 600., n), np.linspace(350., 650., n),
        np.eye(n), np.full(n, .7), 20000., [1., .2j, .1], np.full((3, n), .03j))


@pytest.mark.parametrize('count',[0,1,1000])
def test_native_heap_archive_preserves_legacy_order(count):
    from matrix_trinity.vibronic_checkpoint import _heap_arrays, _restore_heap
    rng=np.random.default_rng(53)
    cost=rng.normal(size=count)
    node=np.arange(count,dtype=np.int64)
    axis=rng.integers(-1,27,size=count,dtype=np.int64)
    heap=_restore_heap(cost,node,axis)
    legacy=list(heap)
    actual=_heap_arrays(heap)
    for values,expected in zip(actual,(cost,node,axis),strict=True):
        np.testing.assert_array_equal(values,expected)
    assert list(_restore_heap(*actual))==legacy


def bank(n=2):
    c = np.array([1., .3j, 0.])
    h = np.array([np.full(n, .1j), np.full(n, -.15), np.full(n, .2)])
    # Indefinite form and an identically canceling signed observable.
    w = np.array([np.diag([1., -2., 0.]), np.zeros((3, 3)),
                  [[0., 1j, 0.], [-1j, 0., .3], [0., .3, 0.]]], complex)
    return c, h, w


def as_mapping(result):
    return {(tuple(a), tuple(b)): values for a, b, values in zip(result['initial_quanta'],
        result['final_quanta'], result['strengths'].T, strict=True)}


@pytest.mark.parametrize('kind', ['absorption', 'emission'])
def test_adaptive_signed_bank_matches_enumeration_and_td_bound(kind):
    m = model(); c, h, w = bank()
    controls = dict(temperature_K=180., kind=kind, maximum_initial_quanta=6,
        maximum_final_quanta=8, maximum_class=2, maximum_states=5000,
        maximum_transitions=5000, maximum_integrals=50000, workers=2)
    a = harmonic_operator_spectrum(m, c, w, gradients=h, selection='adaptive',
        target_fraction=.99999, selection_maximum_per_mode_quanta=8, **controls)
    b = harmonic_operator_spectrum(m, c, w, gradients=h, **controls)
    aa, bb = as_mapping(a), as_mapping(b)
    assert aa.keys() <= bb.keys()
    np.testing.assert_allclose(list(aa.values()), [bb[k] for k in aa], atol=2e-15)
    td = harmonic_operator_spectrum(m, c, w, gradients=h, method='TD', temperature_K=180.,
        kind=kind, time_points=33, time_step_fs=.25, workers=2)
    error = abs(a['strengths'] @ np.exp(-1j*np.outer(a['wavenumbers_cm'],
        td['times_fs'])*__import__('matrix_trinity.vibronic_harmonic', fromlist=['PHASE_PER_CM_FS']).PHASE_PER_CM_FS)-td['correlations'])
    assert np.all(error <= a['diagnostics']['observable_omission_bounds'][:, None]+2e-12)
    assert np.all(a['strengths'][1] == 0)
    assert a['diagnostics']['computed_bank_norm'] > 0


def test_pure_ht_high_classes_use_bank_guide_and_positive_stopping():
    m = model(5); c = np.zeros(1); h = np.full((1, 5), .3)
    a = harmonic_operator_spectrum(m, c, np.zeros((1, 1, 1)), gradients=h,
        selection='adaptive', target_fraction=.99, maximum_states=40000,
        maximum_transitions=40000, maximum_integrals=150000, workers=1,
        selection_maximum_per_mode_quanta=12)
    assert a['diagnostics']['converged']
    assert a['diagnostics']['maximum_class_evaluated'] > 2
    assert np.all(a['strengths'] == 0)
    assert a['diagnostics']['missing_bank_norm'] <= .01*a['bank_norm_sum_rule']


@pytest.mark.parametrize('engine', ['dipole', 'bank'])
@pytest.mark.parametrize('exhaust', ['transitions', 'cache'])
def test_restart_grows_budget_without_losing_pending_states(tmp_path, engine, exhaust):
    path = tmp_path/'restart.npz'; m = model(); c, h, w = bank()
    common = dict(selection='adaptive', target_fraction=1., selection_batch_size=7,
        selection_maximum_per_mode_quanta=10, maximum_initial_quanta=10,
        maximum_final_quanta=10, maximum_class=2, workers=1)
    def run(**controls):
        if engine == 'dipole':
            return harmonic_vibronic_ti(m, line_format='columns', **common, **controls)
        return harmonic_operator_spectrum(m, c, w, gradients=h, **common, **controls)
    small = dict(maximum_states=4 if exhaust == 'transitions' else 5000,
        maximum_transitions=4 if exhaust == 'transitions' else 5000,
        maximum_integrals=4 if exhaust == 'cache' else 50000)
    first = run(checkpoint_path=path, checkpoint_interval_batches=1, **small)
    assert not first['diagnostics']['converged']
    if exhaust == 'cache': assert first['diagnostics']['pending_transitions'] > 0
    limits = dict(maximum_states=5000, maximum_transitions=5000, maximum_integrals=50000)
    continued = run(checkpoint_path=path, resume=True, **limits)
    full = run(**limits)
    assert continued['diagnostics']['checkpoint_resumed']
    if engine == 'dipole':
        a, b = continued['line_columns'], full['line_columns']
        np.testing.assert_array_equal(a['initial_quanta'], b['initial_quanta'])
        np.testing.assert_array_equal(a['final_quanta'], b['final_quanta'])
        np.testing.assert_allclose(a['weighted_strength_au2'], b['weighted_strength_au2'], atol=0, rtol=0)
    else:
        aa, bb = as_mapping(continued), as_mapping(full)
        assert aa.keys() == bb.keys()
        np.testing.assert_allclose(list(aa.values()), [bb[k] for k in aa], atol=2e-15)
    assert continued['diagnostics']['cached_integrals'] == full['diagnostics']['cached_integrals']


def test_restart_identity_integrity_and_safe_overwrite(tmp_path):
    path = tmp_path/'checkpoint.npz'; m = model(1)
    controls = dict(selection='adaptive', checkpoint_path=path, maximum_states=3,
                    maximum_transitions=3, maximum_integrals=100, workers=1)
    harmonic_vibronic_ti(m, **controls)
    with pytest.raises(FileExistsError): harmonic_vibronic_ti(m, **controls)
    with pytest.raises(ValueError, match='identity mismatch'):
        harmonic_vibronic_ti(replace(m, electronic_gap_cm=m.electronic_gap_cm+1), resume=True, **controls)
    with pytest.raises(ValueError, match='smaller'):
        harmonic_vibronic_ti(m, resume=True, **{**controls, 'maximum_states': 1})
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    arrays['cache_values'][0] += .01
    with path.open('wb') as stream: np.savez(stream, **arrays)
    with pytest.raises(ValueError, match='integrity'):
        harmonic_vibronic_ti(m, resume=True, **controls)


def test_records_checkpoint_thermal_and_noop_resume(tmp_path):
    m = model(1); path = tmp_path/'thermal.npz'
    controls = dict(selection='adaptive', checkpoint_path=path, temperature_K=200.,
        maximum_states=1000, maximum_transitions=1000, maximum_integrals=10000,
        selection_maximum_per_mode_quanta=10, workers=1, target_fraction=.99)
    a = harmonic_vibronic_ti(m, **controls)
    b = harmonic_vibronic_ti(m, resume=True, **controls)
    assert a['lines'] == b['lines']
    assert a['diagnostics']['evaluated_transitions'] == b['diagnostics']['evaluated_transitions']
    assert b['diagnostics']['converged']


@pytest.mark.parametrize('engine', ['dipole', 'bank'])
def test_interrupted_run_resumes_without_rebuilding_proposal(tmp_path, monkeypatch, engine):
    from matrix_trinity import vibronic_selection as selection
    from matrix_trinity import vibronic_checkpoint as checkpoints
    path = tmp_path/'interrupted.npz'; m = model(); c, h, w = bank()
    controls = dict(selection='adaptive', target_fraction=1., selection_batch_size=3,
        selection_maximum_per_mode_quanta=8, maximum_initial_quanta=8,
        maximum_final_quanta=8, maximum_class=2, maximum_states=2000,
        maximum_transitions=2000, maximum_integrals=10000, workers=1)
    def run(**extras):
        if engine == 'dipole': return harmonic_vibronic_ti(m, line_format='columns', **controls, **extras)
        return harmonic_operator_spectrum(m, c, w, gradients=h, **controls, **extras)
    full = run()
    original = checkpoints.AdaptiveCheckpoint.save
    calls = 0
    def interrupt_after_atomic_save(self, *args, **kwargs):
        nonlocal calls
        original(self, *args, **kwargs)
        calls += 1
        if calls == 2: raise InterruptedError('simulated interruption')
    monkeypatch.setattr(checkpoints.AdaptiveCheckpoint, 'save', interrupt_after_atomic_save)
    with pytest.raises(InterruptedError):
        run(checkpoint_path=path, checkpoint_interval_batches=1, checkpoint_interval_seconds=0.)
    monkeypatch.setattr(checkpoints.AdaptiveCheckpoint, 'save', original)
    def forbidden(*args, **kwargs): raise AssertionError('proposal recomputed on restart')
    monkeypatch.setattr(selection, 'conditional_occupation_proposal', forbidden)
    continued = run(checkpoint_path=path, resume=True)
    if engine == 'dipole':
        np.testing.assert_array_equal(continued['line_columns']['final_quanta'], full['line_columns']['final_quanta'])
        np.testing.assert_array_equal(continued['line_columns']['weighted_strength_au2'], full['line_columns']['weighted_strength_au2'])
    else:
        np.testing.assert_array_equal(continued['final_quanta'], full['final_quanta'])
        np.testing.assert_allclose(continued['strengths'], full['strengths'], atol=2e-15)


def test_failed_atomic_write_preserves_previous_checkpoint(tmp_path, monkeypatch):
    import matrix_trinity.vibronic_checkpoint as checkpoint
    path = tmp_path/'atomic.npz'; m = model(1)
    controls = dict(selection='adaptive', checkpoint_path=path, maximum_states=3,
        maximum_transitions=3, maximum_integrals=100, workers=1)
    harmonic_vibronic_ti(m, **controls)
    original = path.read_bytes()
    def fail(*args, **kwargs): raise OSError('simulated disk failure')
    monkeypatch.setattr(checkpoint, 'write_npz_blocks', fail)
    with pytest.raises(OSError, match='disk failure'):
        harmonic_vibronic_ti(m, resume=True, **controls)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('spectroscopy', ['ecd', 'cpl', 'mcd', 'tpa', 'tpcd'])
def test_adaptive_native_optical_workflow(spectroscopy, tmp_path):
    import json
    from pathlib import Path
    from matrix_trinity.vibronic_optical_workflow import run_esalc_optical_workflow
    path = Path(__file__).resolve().parents[1]/'examples'/'trinity'/'optical'/(spectroscopy+'.json')
    configuration = json.loads(path.read_text())
    configuration['controls'].update(method='TI', selection='adaptive', target_fraction=.99,
        maximum_initial_quanta=32, maximum_final_quanta=64, maximum_class=None,
        selection_maximum_per_mode_quanta=64, workers=1, checkpoint_path=str(tmp_path/'optical.npz'))
    result = run_esalc_optical_workflow(configuration)
    assert result['result']['diagnostics']['converged']
    configuration['controls']['resume'] = True
    restarted = run_esalc_optical_workflow(configuration)
    assert restarted['result']['diagnostics']['checkpoint_resumed']
    assert restarted['result']['diagnostics']['evaluated_transitions'] == result['result']['diagnostics']['evaluated_transitions']


def test_zero_operator_bank_circular_spectrum_converges_without_lines():
    from matrix_trinity.vibronic_optical import harmonic_circular_spectrum
    result = harmonic_circular_spectrum(model(1), np.zeros(3), np.zeros(3),
        selection='adaptive', workers=1)
    assert result['diagnostics']['converged']
    assert result['diagnostics']['evaluated_transitions'] == 0
    assert not result['dissymmetry_valid'].size
    np.testing.assert_array_equal(result['diagnostics']['observable_omission_bounds'], 0.)
