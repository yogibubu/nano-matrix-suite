import numpy as np

from matrix_rovib.lam_pdvci_rotation import dress_lam_rotation_block
from matrix_pdvci.effective import (CanonicalWaveOperator,canonical_wavefunction_orders,
    second_order_transition_property_orders,_graded_transition_contraction)


def test_small_rotational_space_recovers_a_virtual_quadratic_completion():
    gap=400.;coupling=.4
    h=np.diag([0.,gap]);linear=np.zeros((3,2,2));linear[2,0,1]=linear[2,1,0]=coupling
    quadratic=np.zeros((3,3,2,2))
    for a in range(3):quadratic[a,a]=np.eye(2)*.2
    quadratic[2,2,0,0]+=coupling**2/gap
    blocks=dress_lam_rotation_block(h,linear,quadratic,[0,0],[0],1,target_vibrations_per_sector=1)
    result=blocks[0]
    assert result['status']=='accepted' and result['selected_vibrations']==1
    # The matched positive completion and virtual response cancel through
    # second order; no extra vibrational state is diagonalized in P.
    np.testing.assert_allclose(result['energies_cm'],.4,atol=2e-8,rtol=0)


def test_rectangular_projected_wave_grades_match_full_property_transform():
    rng=np.random.default_rng(21)
    final=CanonicalWaveOperator((0,2),(1,3),rng.normal(size=(2,2))*.02,rng.normal(size=(2,2))*.001)
    initial=CanonicalWaveOperator((0,2,4),(1,3),rng.normal(size=(2,3))*.02,rng.normal(size=(2,3))*.001)
    operators=tuple(rng.normal(size=(4,5)) for _ in range(3))
    cf=np.linalg.qr(rng.normal(size=(2,1)))[0];ci=np.linalg.qr(rng.normal(size=(3,2)))[0]
    full=second_order_transition_property_orders(operators,final,initial)
    projected=_graded_transition_contraction(operators,
        canonical_wavefunction_orders(final,4,cf),canonical_wavefunction_orders(initial,5,ci))
    for a,b in zip(full,projected):np.testing.assert_allclose(b,cf.T@a@ci,atol=1e-13,rtol=0)


def test_rotation_rejects_invalid_indices_nonfinite_data_and_workspace():
    import pytest
    h=np.diag([0.,400.]);l=np.zeros((3,2,2));q=np.zeros((3,3,2,2))
    for extra in (dict(selected_vibrations=[0.5]),dict(J=float('nan')),
                  dict(J=True),dict(maximum_workspace_bytes=0)):
        args=dict(selected_vibrations=[0],J=1,target_vibrations_per_sector=1)
        args.update(extra)
        with pytest.raises(ValueError):dress_lam_rotation_block(h,l,q,[0,0],**args)
    with pytest.raises(MemoryError):
        dress_lam_rotation_block(h,l,q,[0,0],[0],1,target_vibrations_per_sector=1,maximum_workspace_bytes=1)
    h[0,0]=np.nan
    with pytest.raises(ValueError):dress_lam_rotation_block(h,l,q,[0,0],[0],1)


def test_symmetric_pair_contraction_matches_explicit_rotational_sum():
    from matrix_rovib.lam_rotation import _rotational_operators
    rng=np.random.default_rng(72);h=np.diag([0.,10.]);l=np.zeros((3,2,2))
    q=np.zeros((3,3,2,2))
    for a in range(3):
        for b in range(a,3):q[a,b]=q[b,a]=np.diag(rng.normal(size=2)*.02)
    result=dress_lam_rotation_block(h,l,q,[0,1],[0,1],2,target_vibrations_per_sector=1)
    rot=_rotational_operators(2,'Ir')
    for i in range(2):
        reference=h[i,i]*np.eye(5,dtype=complex)
        for a in range(3):
            for b in range(3):reference+=q[a,b,i,i]*.5*(rot[a]@rot[b]+rot[b]@rot[a])
        np.testing.assert_allclose(result[i]['energies_cm'],np.linalg.eigvalsh(reference),atol=1e-12)


def test_factorized_transition_orders_match_rectangular_dense_operator(monkeypatch):
    from matrix_rovib.lam_pdvci_rotation import lam_pdvci_transition_orders
    from matrix_rovib.native_rotor import dipole_transition_matrix
    from matrix_rovib.herman_wallis import body_fixed_direction_cosines
    rng=np.random.default_rng(9)
    mu=rng.normal(size=(3,2,3))+1j*rng.normal(size=(3,2,3))
    def endpoint(J,n,k):
        return dict(status='accepted',J=J,vibration_indices=np.arange(n),
            wavefunction_orders=tuple((rng.normal(size=(n*(2*J+1),k))+
                                      1j*rng.normal(size=(n*(2*J+1),k)))*.03**p for p in range(3)))
    lo=endpoint(1,2,2);up=endpoint(2,3,3)
    dense=sum(np.kron(mu[i],dipole_transition_matrix(1,2,a)) for i,a in enumerate('abc'))
    dense=sum(np.kron(mu[i],body_fixed_direction_cosines(1,2)[i]) for i in range(3))
    expected=_graded_transition_contraction((dense,np.zeros_like(dense),np.zeros_like(dense)),
        lo['wavefunction_orders'],up['wavefunction_orders'])
    def forbidden(*args,**kwargs):raise AssertionError('A full Kronecker transition was allocated')
    monkeypatch.setattr(np,'kron',forbidden)
    for x,y in zip(lam_pdvci_transition_orders(lo,up,mu),expected):
        np.testing.assert_allclose(x,y,atol=2e-13,rtol=1e-13)
    import pytest
    up['vibration_indices']=np.array([.5,1,2])
    with pytest.raises(ValueError):lam_pdvci_transition_orders(lo,up,mu)


def test_factorized_source_action_matches_the_full_rotational_matrix():
    from matrix_rovib.lam_pdvci_rotation import apply_lam_rotation_operator
    from matrix_rovib.lam_rotation import _rotational_operators
    rng=np.random.default_rng(22);h=rng.normal(size=(3,3));h=h+h.T
    l=rng.normal(size=(3,3,3));q=rng.normal(size=(3,3,3,3));q=(q+q.swapaxes(0,1))/2
    angular=_rotational_operators(2,'Ir');source=np.kron(h,np.eye(5)).astype(complex)
    for a in range(3):
        source+=np.kron(l[a],angular[a])
        for b in range(3):source+=np.kron(q[a,b],.5*(angular[a]@angular[b]+angular[b]@angular[a]))
    c=rng.normal(size=(15,2))+1j*rng.normal(size=(15,2))
    np.testing.assert_allclose(apply_lam_rotation_operator(h,l,q,2,c),source@c,atol=1e-13)


def test_passive_rotational_correction_enters_source_and_dressing():
    from matrix_rovib.lam_pdvci_rotation import apply_lam_rotation_operator
    h=np.diag([0.,400.]);l=np.zeros((3,2,2));q=np.zeros((3,3,2,2))
    for a in range(3):q[a,a]=np.eye(2)*.2
    extra=np.diag([.001,.002,.003])
    r=dress_lam_rotation_block(h,l,q,[0,0],[0],1,target_vibrations_per_sector=1,rotational_correction_cm=extra)[0]
    np.testing.assert_allclose(r['energies_cm'],[.401,.402,.403],atol=1e-12)
    source=apply_lam_rotation_operator(h,l,q,1,np.eye(6),rotational_correction_cm=extra)
    np.testing.assert_allclose(source,np.kron(h,np.eye(3))+np.kron(np.eye(2),.4*np.eye(3)+extra),atol=1e-12)
