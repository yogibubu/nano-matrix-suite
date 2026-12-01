"""Full small-system validation: actual internal maps, not Cartesian aliases."""
import numpy as np
import pytest
from pathlib import Path


@pytest.fixture(params=['water_dimer', 'ethanol', 'benzene'])
def sonic_case(tmp_path, request):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section, write_interaction_center_section
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / 'input.xyzin'
    preprocess_to_enriched_xyz(root / f'packages/matrix-oracle/src/matrix_oracle/data/examples/{request.param}.xyz', path)
    write_fragment_build_section(path)
    write_validation_section(path)
    write_interaction_center_section(path)
    return path


@pytest.mark.parametrize('kind', ['simple_redundant', 'simple_delocalized', 'hessian_modes'])
def test_maps_seed_and_nonlinear_reconstruction(sonic_case, kind):
    from matrix_link.optimizer import coordinate_model_from_xyzin, _initial_optimizer_hessian_selection, OptimizerSettings
    model = coordinate_model_from_xyzin(sonic_case, kind=kind, task_regime='MINIMUM')
    runtime = model.simple_chart_runtime
    xyz = runtime.reference
    j, b = runtime.maps(xyz)
    t = runtime.tangent
    np.testing.assert_allclose(j @ np.linalg.pinv(j, rcond=1.e-10), t @ t.T, atol=1.e-8)
    translations = np.tile(np.eye(3), (len(xyz), 1))
    np.testing.assert_allclose(t.T @ translations, 0., atol=1.e-8)
    rotations = np.column_stack([np.cross(xyz-xyz.mean(0), a).ravel() for a in np.eye(3)])
    np.testing.assert_allclose(t.T @ rotations, 0., atol=1.e-7)
    h, source = _initial_optimizer_hessian_selection(model, OptimizerSettings(step_model='dense_rfo'),
        initial_hessian=None, coordinates_angstrom=xyz, xyzin_path=sonic_case)
    assert source == 'oracle-xtb-anc-' + kind + '-congruence'
    dx = t @ (np.random.default_rng(8).normal(size=t.shape[1])*.001)
    dq = b @ dx
    hx = runtime.oracle_hessian.cartesian_action(dx)
    assert dq @ h @ dq == pytest.approx(dx @ hx, rel=1.e-7, abs=1.e-10)
    finite_xyz = xyz + dx.reshape(xyz.shape)
    q = runtime.actual_q(finite_xyz)
    reconstructed, audit = runtime.realize(q)
    assert audit['converged']
    np.testing.assert_allclose(reconstructed, finite_xyz, atol=2.e-8)
    if kind == 'hessian_modes':
        np.testing.assert_allclose(h, np.diag(np.diag(h)), atol=1.e-8)
    elif kind == 'simple_redundant':
        assert len(model.labels) > t.shape[1]
        assert all(p.function in {'R','A','L','D'} for p in runtime.primitives)
        assert sum(p.function == 'R' for p in runtime.primitives) == len(xyz)*(len(xyz)-1)//2
        assert audit['method'] == 'SIMPLE_REDUNDANT_NONLINEAR_LEAST_SQUARES'
        eps = 1.e-6
        fd = runtime.difference(runtime.evaluate(xyz+eps*dx.reshape(xyz.shape))[0],
                                runtime.evaluate(xyz-eps*dx.reshape(xyz.shape))[0])/(2*eps)
        np.testing.assert_allclose(fd, b @ dx, atol=2.e-8)
        # Dual map and gradient agree for a physical Cartesian tangent.
        g = np.random.default_rng(3).normal(size=xyz.size)
        assert (j.T @ g) @ dq == pytest.approx(g @ dx, abs=1.e-9)
    else:
        assert len(model.labels) == t.shape[1]
        assert runtime.primitive_transformation.shape == (t.shape[1], len(runtime.primitives))
        assert audit['method'] in {
            'SIMPLE_DELOCALIZED_NONLINEAR_BACKTRANSFORM',
            'SIMPLE_DELOCALIZED_SAFEGUARDED_NEWTON',
        }
        np.testing.assert_allclose(b @ j, np.eye(len(model.labels)), atol=1.e-8)


def test_unqualified_paths_rejected(sonic_case):
    from matrix_link import coordinate_model_from_xyzin
    with pytest.raises(ValueError, match='explicit pair error tolerance'):
        coordinate_model_from_xyzin(sonic_case, kind='simple_redundant', task_regime='MINIMUM', matrix_free=True)
    with pytest.raises(ValueError, match='not a matrix-free route'):
        coordinate_model_from_xyzin(sonic_case, kind='simple_delocalized', task_regime='MINIMUM',
                                    matrix_free=True, pair_error_tolerance=1.e-4)
    with pytest.raises(ValueError, match='full minimum'):
        coordinate_model_from_xyzin(sonic_case, kind='hessian_modes', task_regime='TRANSITION_STATE')


def test_delocalized_rebase_refreshes_the_rigid_free_tangent(sonic_case):
    from matrix_link.optimizer import coordinate_model_from_xyzin

    model = coordinate_model_from_xyzin(
        sonic_case, kind='simple_delocalized', task_regime='MINIMUM'
    )
    chart = model.simple_chart_runtime
    angle = 0.37
    rotation = np.asarray(
        (
            (np.cos(angle), -np.sin(angle), 0.0),
            (np.sin(angle), np.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    center = np.mean(chart.reference, axis=0)
    rotated = (chart.reference - center) @ rotation.T + center
    condition = chart.rebase_delocalized(rotated)

    assert np.isfinite(condition)
    assert condition < 1.0e6
    np.testing.assert_allclose(chart.actual_q(rotated), 0.0, atol=1.0e-12)
    jacobian, differential = chart.maps(rotated)
    np.testing.assert_allclose(
        differential @ jacobian,
        np.eye(chart.tangent.shape[1]),
        atol=1.0e-8,
    )


def test_sparse_redundant_maps_and_backtransform(sonic_case, tmp_path, monkeypatch):
    from matrix_link.optimizer import coordinate_model_from_xyzin, GeometryEvaluationService, OptimizerSettings
    full = coordinate_model_from_xyzin(sonic_case, kind='simple_redundant', task_regime='MINIMUM').simple_chart_runtime
    j, _ = full.maps(full.reference)
    model = coordinate_model_from_xyzin(sonic_case, kind='simple_redundant', task_regime='MINIMUM',
                                       matrix_free=True, pair_error_tolerance=1.e-4)
    chart = model.sparse_simple_runtime
    service = GeometryEvaluationService(xyzin_path=sonic_case, run_dir=tmp_path/'sparse',
        coordinate_model=model, settings=OptimizerSettings(step_model='lbfgs', initial_hessian_pair_tolerance=1.e-4), engine_command='true')
    from scipy.sparse import csr_matrix
    def forbidden(*args, **kwargs):
        raise AssertionError('dense primitive matrix/pseudoinverse on sparse production path')
    monkeypatch.setattr(csr_matrix, 'toarray', forbidden)
    monkeypatch.setattr(np.linalg, 'pinv', forbidden)
    rng = np.random.default_rng(19)
    q = rng.normal(size=j.shape[1])
    g = rng.normal(size=j.shape[0])
    np.testing.assert_allclose(chart.forward(q, chart.reference), j @ q, atol=2.e-8)
    np.testing.assert_allclose(chart.adjoint(g, chart.reference), j.T @ g, atol=2.e-8)
    dx = chart.projector.project(g)*.001
    target = chart.reference+dx.reshape(chart.reference.shape)
    rebuilt, audit = chart.realize(chart.actual_q(target))
    np.testing.assert_allclose(rebuilt, target, atol=2.e-8)
    assert audit['converged']
    np.testing.assert_allclose(service.project_cartesian_to_active_tangent(g), chart.projector.project(g))


def test_bounded_modes_keep_full_tangent(sonic_case, tmp_path):
    from matrix_link.optimizer import (coordinate_model_from_xyzin, GeometryEvaluationService,
        OptimizerSettings, _matrix_free_sycart_davidson_preconditioner)
    model = coordinate_model_from_xyzin(sonic_case, kind='hessian_modes', task_regime='MINIMUM',
                                       matrix_free=True, pair_error_tolerance=1.e-4)
    service = GeometryEvaluationService(xyzin_path=sonic_case, run_dir=tmp_path/'modes',
        coordinate_model=model, settings=OptimizerSettings(step_model='lbfgs', initial_hessian_pair_tolerance=1.e-4), engine_command='true')
    inverse, audit = _matrix_free_sycart_davidson_preconditioner(service, model)
    assert inverse.eigenvectors.shape[1] <= 12
    assert not audit['dense_matrix_materialized']
    assert audit['retained_complement'] == 'ALL_PROJECTED_CARTESIAN_DIRECTIONS'
    runtime = model.sycart_matrix_free_runtime
    g = np.random.default_rng(3).normal(size=runtime.cartesian_dimension)
    np.testing.assert_allclose(service.cartesian_step_from_optimizer(g), runtime.project(g), atol=1.e-12)
    np.testing.assert_allclose(runtime.project(inverse.apply(g)), inverse.apply(g), atol=1.e-10)


def test_post_anc_congruence_audit(sonic_case):
    from matrix_link.optimizer import coordinate_model_from_xyzin
    from matrix_smith.hessian_locality_audit import audit_conditioned_hessian
    full = coordinate_model_from_xyzin(sonic_case, kind='hessian_modes', task_regime='MINIMUM').simple_chart_runtime
    result = audit_conditioned_hessian(sonic_case, full.tangent, pair_tolerance=1.e-4)
    assert result['passed']
    assert not result['production_linear_scaling_certificate']
    assert not result['conditioned_error_certified']


def test_local_sycart_needs_no_serialized_dense_basis(sonic_case):
    from matrix_link.optimizer import coordinate_model_from_xyzin
    model = coordinate_model_from_xyzin(sonic_case, kind='sycart', task_regime='MINIMUM',
                                       matrix_free=True, pair_error_tolerance=1.e-4)
    assert model.sycart_matrix_free_runtime is not None
    assert model.directions_angstrom.shape[1] == 0


def test_local_rigid_projector_never_scores_pairs(sonic_case, monkeypatch):
    from matrix_oracle import build_initial_hessian
    import matrix_oracle.initial_hessian as module
    def forbidden(*args, **kwargs):
        raise AssertionError('quadratic reference ANC called on local production path')
    monkeypatch.setattr(module, '_condition_anc_eigenvalues', forbidden)
    source = build_initial_hessian(sonic_case, pair_error_tolerance=1.e-4)
    assert source.audit['rigid_mode_pair_comparisons'] == 0
    assert source.audit['rigid_mode_storage'] <= 6*source.coordinates_angstrom.size
    q = source.external_rows
    np.testing.assert_allclose(q @ q.T, np.eye(len(q)), atol=1.e-12)
    for row in q:
        np.testing.assert_allclose(source.cartesian_action(row), 0., atol=1.e-10)
    from matrix_smith.sonic_hessian import build_sonic_hessian
    sh = build_sonic_hessian(sonic_case, oracle_hessian=source)
    j = np.random.default_rng(83).normal(size=(source.coordinates_angstrom.size,4))
    expected = np.column_stack([j.T@source.cartesian_action(column) for column in j.T])
    np.testing.assert_allclose(sh.dense(j), expected, atol=1.e-10)


def test_analytic_rigid_fields_cover_linear_and_single_atom():
    from matrix_oracle.local_anc import rigid_motion_rows
    for xyz, expected in [(np.zeros((1,3)), 3),
        (np.array([[-1.,0,0],[0,0,0],[1.2,0,0]]),5),
        (np.array([[0.,0,0],[1.,0,0],[0,1.,0]]),6)]:
        rows = rigid_motion_rows(xyz)
        assert len(rows) == expected
        np.testing.assert_allclose(rows@rows.T, np.eye(expected), atol=1.e-12)


def test_same_physical_initial_rfo_step_and_cached_realization(sonic_case, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from matrix_link.optimizer import (coordinate_model_from_xyzin, GeometryEvaluationService,
        OptimizerSettings, _geometric_trust_region_step)
    from matrix_link.optimizer_convergence import convergence_gradient
    settings = OptimizerSettings(step_model='dense_rfo', convergence_profile='geometry_seed')
    physical_steps = []
    for kind in ['simple_redundant', 'simple_delocalized', 'hessian_modes']:
        model = coordinate_model_from_xyzin(sonic_case, kind=kind, task_regime='MINIMUM')
        runtime = model.simple_chart_runtime
        xyz = runtime.reference
        service = GeometryEvaluationService(xyzin_path=sonic_case, run_dir=tmp_path/kind,
                    coordinate_model=model, settings=settings, engine_command='true')
        gx = np.random.default_rng(6).normal(size=xyz.size)*.001
        current = SimpleNamespace(coordinates_angstrom=xyz, gradient_hartree_per_bohr=gx)
        g = service.optimizer_covector_from_cartesian(gx, xyz)
        h = runtime.hessian(xyz)
        proposal = _geometric_trust_region_step(service, current, np.zeros(len(g)),
            h, g, .1, settings, metric=service.optimizer_metric(xyz))
        physical_steps.append(service.cartesian_step_from_optimizer(proposal.step, xyz))
        np.testing.assert_allclose(convergence_gradient(current, g, settings, service),
            runtime.tangent @ runtime.tangent.T @ gx, atol=1.e-9)
        q = runtime.actual_q(xyz+(runtime.tangent[:,0]*.001).reshape(xyz.shape))
        expected = service.coordinates_from_q(q)
        monkeypatch.setattr(runtime, 'realize', lambda *a, **kw: pytest.fail('repeated back-transformation'))
        np.testing.assert_array_equal(service.coordinates_from_q(q), expected)
    np.testing.assert_allclose(physical_steps[0], physical_steps[1], atol=2.e-9)


def test_linear_bends_have_finite_analytic_maps(tmp_path):
    from matrix_smith.simple_optimizer_chart import build_simple_optimizer_chart
    xyz = np.array([[-1.2, 0., 0.], [0., 0., 0.], [1.2, 0., 0.]])
    path = tmp_path/'linear.xyz'
    path.write_text('3\nlinear CO2\nO -1.2 0 0\nC 0 0 0\nO 1.2 0 0\n')
    rigid = np.column_stack([np.tile(np.eye(3), (3, 1)),
                             *[np.cross(xyz, axis).ravel() for axis in np.eye(3)]])
    u, s, _ = np.linalg.svd(rigid, full_matrices=True)
    tangent = u[:, np.count_nonzero(s > 1.e-10):]
    chart = build_simple_optimizer_chart(path, 'simple_redundant', tangent)
    assert any(p.function == 'L' for p in chart.primitives)
    _, b = chart.evaluate(xyz)
    dx = tangent @ np.random.default_rng(32).normal(size=tangent.shape[1])
    eps = 1.e-6
    fd = chart.difference(chart.evaluate(xyz+eps*dx.reshape(xyz.shape))[0],
                          chart.evaluate(xyz-eps*dx.reshape(xyz.shape))[0])/(2*eps)
    np.testing.assert_allclose(fd, b @ dx, atol=1.e-7)
