import numpy as np
import pytest
from matrix_rovib.affine_block_fit import fit_affine_level_blocks


def test_affine_fit_recovers_offsets_and_analytic_response():
    h=np.diag([0.,10.,23.,41.]);ds=np.array([np.diag([0.,1.,0.,0.]),np.diag([0.,0.,1.,0.]),np.diag([0.,0.,0.,1.])])
    ds[0,1,2]=ds[0,2,1]=.08
    target=np.array([.4,-.3,.6]);values=np.linalg.eigvalsh(h+np.einsum('p,pij->ij',target,ds))
    observations=[('b',i,'b',0,values[i]-values[0],.001) for i in (1,2,3)]
    result=fit_affine_level_blocks({'b':(h,ds)},observations,np.zeros(3),[-2]*3,[2]*3,[1]*3)
    assert result['result'].success
    assert result['result'].x==pytest.approx(target,abs=1e-7)
    step=1e-5
    for k in range(3):
        plus=target.copy();minus=target.copy();plus[k]+=step;minus[k]-=step
        ep=np.linalg.eigvalsh(h+np.einsum('p,pij->ij',plus,ds))
        em=np.linalg.eigvalsh(h+np.einsum('p,pij->ij',minus,ds))
        fd=((ep[1:]-ep[0])-(em[1:]-em[0]))/(2*step)
        assert result['jacobian'][:,k]==pytest.approx(fd,abs=1e-7)


def test_affine_fit_rejects_nonhermitian_block():
    with pytest.raises(ValueError,match='Hermitian'):
        fit_affine_level_blocks({'b':(np.array([[0.,1.],[0.,2.]]),np.zeros((1,2,2)))},[('b',1,'b',0,2.,.1)],[0],[-1],[1],[1])


def test_isolated_band_tensor_keeps_virtual_coriolis_term():
    from matrix_rovib import isolated_band_rotational_tensor
    linear=np.zeros((3,2,2));linear[0,0,1]=linear[0,1,0]=2.
    quadratic=np.zeros((3,3,2,2))
    for i,b in enumerate([10.,5.,3.]):quadratic[i,i]=np.eye(2)*b
    tensor=isolated_band_rotational_tensor([0.,100.],linear,quadratic)
    assert tensor==pytest.approx(np.diag([9.96,5.,3.]))
    with pytest.raises(ValueError,match='degenerate'):
        isolated_band_rotational_tensor([0.,0.],linear,quadratic)


def test_quantum_predicate_matches_weighted_closed_form():
    h=np.diag([0.,1.]);d=np.array([np.diag([0.,1.])])
    result=fit_affine_level_blocks({'b':(h,d)},[('b',1,'b',0,2.,.2)],[0.],[-2.],[2.],[1.],predicate_values=[0.],predicate_sigmas=[.5])
    assert result['result'].success
    assert result['result'].x[0]==pytest.approx(25/29,abs=1e-9)


def test_nonlinear_coefficient_map_and_partial_reference():
    h=np.diag([0.,10.,20.,100.]);ds=np.array([np.diag([0.,1.,0.,0.]),np.diag([0.,0.,1.,0.])]);ref=np.eye(4)[:,:3];target=np.array([.95,1.02])
    def coefficients(x):f,r=x;return np.array([f*r,f*r*r])
    def jac(x):f,r=x;return np.array([[r,f],[r*r,2*f*r]])
    y=coefficients(target)+[10.,20.]
    out=fit_affine_level_blocks({'b':(h,ds,ref)},[('b',1,'b',0,y[0],.01),('b',2,'b',0,y[1],.01)],[1.,1.],[.5,.5],[1.5,1.5],[.1,.1],coefficient_map=coefficients,coefficient_jacobian=jac)
    assert out['result'].success
    assert out['result'].x==pytest.approx(target,abs=1e-6)


def test_qm_predicate_penalizes_only_selected_parameter():
    h = np.diag([0., 10., 20.])
    derivatives = np.array([np.diag([0., 1., 0.]), np.diag([0., 0., 1.])])
    lines = [('b', 1, 'b', 0, 11., .2), ('b', 2, 'b', 0, 21., .2)]
    result = fit_affine_level_blocks(
        {'b': (h, derivatives)}, lines, np.zeros(2), [-2.] * 2, [2.] * 2,
        [1.] * 2, predicate_indices=[1], predicate_values=[0.], predicate_sigmas=[.5],
    )
    assert result['result'].success
    assert result['result'].x == pytest.approx([1., 25 / 29], abs=1e-8)
    assert result['result'].convergence['augmented_row_count'] == 3
