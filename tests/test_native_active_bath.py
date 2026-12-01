import numpy as np
import pytest
from scipy.linalg import null_space

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_smith import write_sonic_build_sections_from_cartesian
from matrix_trinity.native_active_bath import NativeActiveBathChart


@pytest.fixture(scope='module')
def setup_chart(tmp_path_factory):
    directory = tmp_path_factory.mktemp('native_active_bath')
    path = directory/'water.xyz'
    path.write_text('3\nWater chart control\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\n')
    definition = write_sonic_build_sections_from_cartesian(
        path,directory/'water.xyzin',source_kind='xyz',symmetrize=False)
    masses = np.array([15.99491462,1.00782503,1.00782503])
    xyz = np.array([[0.,0.,0.],[.96,0.,0.],[-.24,.93,0.]])
    xyz -= np.average(xyz,axis=0,weights=masses)
    roots = np.sqrt(masses)[:,None]
    rigid = np.column_stack(
        [(roots*np.broadcast_to(axis,xyz.shape)).ravel() for axis in np.eye(3)]
        +[(roots*np.cross(axis,xyz)).ravel() for axis in np.eye(3)])
    frame = null_space(rigid.T)
    cartesian = frame/np.repeat(np.sqrt(masses),3)[:,None]

    def geometry(a):
        return xyz+(cartesian[:,0]*a[0]+.2*cartesian[:,1]*a[0]**2).reshape(3,3)

    def energy_gradient(position):
        difference = position-xyz
        return float(.5*np.sum(masses[:,None]*difference**2)),masses[:,None]*difference

    model = NativeActiveBathChart(definition,masses,geometry,frame[:,1:],
        active_dimension=1,energy_gradient=energy_gradient)
    return model,geometry,definition,frame,cartesian


def test_native_geometry_preserves_active_surface_exactly(setup_chart):
    model,geometry,*_ = setup_chart
    for a in [-.1,0.,.1]:
        np.testing.assert_allclose(model.geometry([a,0.,0.]),geometry([a]),atol=1e-12)
        control = model.frame_control([a])
        assert control['active_bath_overlap']<1e-12
        assert control['bath_orthonormality_error']<1e-12


def test_native_jacobian_contains_moving_bath_and_internal_curvature(setup_chart):
    model,*_ = setup_chart
    q = np.array([.07,.025,-.018]);h=2e-5
    numerical = np.column_stack([
        ((model.geometry(q+h*axis)-model.geometry(q-h*axis))/(2*h)).ravel()
        for axis in np.eye(3)])
    np.testing.assert_allclose(model.jacobian(q),numerical,atol=2e-8,rtol=2e-7)


def test_native_force_chain_rule_matches_same_potential(setup_chart):
    model,*_ = setup_chart
    q = np.array([.07,.025,-.018]);h=2e-5
    energy,gradient = model.energy_and_gradient(q)
    numerical = np.array([(model.energy_gradient(model.geometry(q+h*axis))[0]
                          -model.energy_gradient(model.geometry(q-h*axis))[0])/(2*h)
                         for axis in np.eye(3)])
    assert energy>0
    np.testing.assert_allclose(gradient,numerical,atol=2e-9,rtol=2e-7)


def test_full_metric_is_inverse_of_complete_vibrational_rotational_gram(setup_chart):
    model,*_ = setup_chart
    q = np.array([.07,.025,-.018])
    xyz = model.geometry(q)/BOHR_TO_ANGSTROM
    tangents = model.jacobian(q).T.reshape(3,3,3)/BOHR_TO_ANGSTROM
    rotations = np.stack([np.cross(axis,xyz) for axis in np.eye(3)])
    vectors = np.concatenate([tangents,rotations])
    covariant = np.einsum('aic,i,bic->ab',vectors,model.masses,vectors)
    metric = model.rovibrational_metric(q)
    np.testing.assert_allclose(metric @ covariant,np.eye(6),atol=2e-12)
    assert np.linalg.eigvalsh(metric).min()>0


def test_chart_boundary_is_reported_without_deleting_a_mode(setup_chart):
    model,_,definition,frame,cartesian = setup_chart
    reference = model.geometry([0.,0.,0.])
    bad = NativeActiveBathChart(definition,model.masses,
        lambda a:reference+(cartesian[:,1]*a[0]).reshape(3,3),
        frame[:,1:],active_dimension=1)
    with pytest.raises(ValueError,match='chart boundary'):
        bad.geometry([0.,0.,0.])


def test_hamiltonian_retains_full_measure_and_rotational_cross_terms(setup_chart):
    model,*_ = setup_chart
    q = np.array([.07,.025,-.018])
    result = model.hamiltonian_coefficients(q)
    metric = model.rovibrational_metric(q)
    assert result['log_volume_weight']==pytest.approx(-.5*np.linalg.slogdet(metric)[1])
    assert result['contravariant_rovibrational_metric'].shape==(6,6)
    assert np.max(abs(metric[:3,3:]))>1e-6
    assert result['measure']=='complete_curved_rovibrational'
    assert not result['separate_flat_measure_pseudopotential_included']


def test_invalid_coordinate_vector_is_rejected(setup_chart):
    model,*_ = setup_chart
    with pytest.raises(ValueError,match='complete active/bath'):
        model.geometry([0.,0.])


def test_reference_projected_gauge_retains_mixed_metric_without_loss_of_rank(setup_chart):
    model,geometry,definition,frame,*_ = setup_chart
    moved = NativeActiveBathChart(definition,model.masses,geometry,frame[:,1:],
        active_dimension=1,bath_gauge='reference_projected')
    q = np.array([.1,.01,-.01])
    assert moved.frame_control(q[:1])['active_bath_overlap']>1e-3
    metric = moved.rovibrational_metric(q)
    assert np.linalg.eigvalsh(metric).min()>0
    assert np.max(abs(metric[:1,1:3]))>1e-4


def test_derivative_at_C1_join_does_not_acquire_a_linear_step_error(setup_chart):
    model,*_ = setup_chart
    function = lambda q: np.where(q>=0,q+3*q*q,q-5*q*q)
    numerical = model._differentiate(function,np.zeros(1),np.ones(1))
    np.testing.assert_allclose(numerical,[1.],atol=1e-12)


def test_forward_native_basis_chain_rule_on_physical_quadrature(setup_chart):
    model,*_ = setup_chart
    q=np.array([.07,.025,-.018]);reference=np.array([0.])
    xyz=model.quadrature_geometry(q)
    value,chain=model.native_basis_coordinates(xyz,reference)
    h=1e-5
    numerical=np.column_stack([(model.native_basis_coordinates(model.quadrature_geometry(q+h*a),reference)[0]
        -model.native_basis_coordinates(model.quadrature_geometry(q-h*a),reference)[0])/(2*h)
        for a in np.eye(3)])
    np.testing.assert_allclose(chain@model.quadrature_jacobian(q),numerical,atol=2e-8)
    assert np.all(np.isfinite(value))


def test_physical_quadrature_does_not_require_an_inverse_native_chart(setup_chart,monkeypatch):
    model,*_ = setup_chart
    q=np.array([.07,.025,-.018])
    _,_,chart,_,_=model._point(tuple(q[:1]))
    def unavailable(_):raise ValueError('inverse chart outside image')
    monkeypatch.setattr(chart,'geometry_at_displacement_angstrom',unavailable)
    with pytest.raises(ValueError,match='outside image'):model.geometry(q)
    actual=model.quadrature_coefficients(q)
    assert actual['quantum_basis_coordinates']=='native_GIC'
    assert np.linalg.eigvalsh(actual['contravariant_rovibrational_metric']).min()>0
