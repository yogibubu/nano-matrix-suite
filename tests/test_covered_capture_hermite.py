"""Native block-deletion and checkpoint replay for the approved local fit."""
import json
from pathlib import Path
import numpy as np
from matrix_kinetics.capture_pes import HermitePatch, EnvelopedHermiteResidual


def load_driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/vrc_tst'))
    import compare_capture_orientation_blend
    return compare_capture_orientation_blend


def test_native_deletion_removes_every_image_of_one_configuration(monkeypatch):
    driver = load_driver(monkeypatch)
    x = np.array([[.2, -.3], [.5, .1], [.8, .4], [.2, .3], [.5, -.1], [.8, -.4]])
    dx = np.broadcast_to(np.eye(2), (6, 2, 2))
    y = np.c_[.01*x[:, 0]**2+.002*x[:, 1]**2, .02*x[:, 0], .004*x[:, 1]]
    patch, err, loo = driver.fit_local_patch(x, dx, y, np.arange(6), 3, 3, np.ones(2), 1e-10)
    for source in range(3):
        omitted = np.array([source, source+3]); retained = np.setdiff1d(np.arange(6), omitted)
        refit = HermitePatch.fit(x[retained], y[retained, 0], y[retained, 1:], dx[retained],
            lengths=np.ones(2), regularization=1e-10)
        prediction = np.column_stack(refit.predict(x[omitted], dx[omitted]))
        np.testing.assert_allclose(loo[omitted], y[omitted]-prediction, atol=1e-9, rtol=2e-6)


def test_covered_candidate_reuses_completed_local_patches(tmp_path, monkeypatch):
    driver = load_driver(monkeypatch)
    q = np.array([[.002, -.1, .2], [.003, .1, -.1], [.005, .3, .2]])
    dq = np.broadcast_to(np.eye(3), (3, 3, 3))
    model = EnvelopedHermiteResidual(q, dq, np.zeros(12), np.ones(3), 0., .2,
        reflection=(1.,)*3, envelope_indices=(0,), envelope_feature_power=-4)
    target = np.c_[.01*q[:, 0]+.001*q[:, 1]**2,
        np.full(3, .01), .002*q[:, 1], np.zeros(3)]
    request = dict(permutations=[[0, 1, 2]], radial_span=.003, regularization=1e-10,
        projection_stop=1, radial_extent=0., envelope_normalization=.2,
        envelope_scale=3., envelope_power=4, extend_geometry_coverage=True,
        checkpoint_local_patches=True)
    (tmp_path/'request.json').write_text(json.dumps(request))
    np.savez(tmp_path/'training.npz', q=q, dq=dq, target=target, envelope=model.envelope_operator(q, dq))
    np.savez(tmp_path/'geometry.npz', q=np.r_[q, [[.004, 2., -3.]]])
    result = driver.candidate((str(tmp_path), .25, .3))
    assert result['maximum_normalized_geometry_distance'] <= .5
    assert result['control_labels_used'] is False
    source = tmp_path/'r0.25_a0.3.model.json'; saved = source.read_bytes()
    (tmp_path/'r0.25_a0.3.json').unlink(); source.unlink()
    def forbidden(*args, **kwargs):raise AssertionError('completed patch was fitted again')
    monkeypatch.setattr(driver, 'fit_local_patch', forbidden)
    replay = driver.candidate((str(tmp_path), .25, .3))
    assert replay == result
    assert source.read_bytes() == saved
