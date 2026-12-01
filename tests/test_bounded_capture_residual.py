import numpy as np
from matrix_zaff.interfragment_couplings import BoundedInterfragmentCouplings
from matrix_smith.fragment_response import rigid_fragment_tangent_frames


def test_bounded_native_residual_full_derivatives_and_limits():
    field=BoundedInterfragmentCouplings(((0,2),(1,2)),(0,1),((0,0),(0,1),(1,1,0)),
        np.array([.01,-.03,.02]),'independent bounded interaction')
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[3.,.6,.2]])
    e,g,h=field.cartesian_jet(xyz);step=1e-4
    displacements=np.eye(xyz.size)*step
    value=lambda d:field((xyz.ravel()+d).reshape(1,-1,3))[0]
    fdg=np.array([(value(d)-value(-d))/(2*step)for d in displacements])*.529177210903
    fdh=np.array([(field.cartesian_jet((xyz.ravel()+d).reshape(-1,3))[1]-field.cartesian_jet((xyz.ravel()-d).reshape(-1,3))[1])/(2*step)for d in displacements]).T*.529177210903
    np.testing.assert_allclose(g,fdg,atol=1e-11)
    np.testing.assert_allclose(h,fdh,atol=1e-11)
    np.testing.assert_allclose(field.gradient_design(xyz[None])[0]@field.coefficients_hartree,g,atol=1e-14)
    assert np.isfinite(field(np.zeros((1,3,3)))[0])
    far=xyz.copy();far[2]+=[1e6,0.,0.]
    assert abs(field(far[None])[0])<1e-20


def test_radial_power_is_not_the_number_of_distinct_primitives():
    import pytest
    terms=BoundedInterfragmentCouplings.terms(4,6)
    assert (0,0,0,1,1,2) in terms
    assert (0,1,2,3) not in terms
    field=BoundedInterfragmentCouplings(((0,2),(1,2),(1,3)),(0,1,2),
        ((0,0,0,1,1,2),),np.array([.02]),'three primitives at sixth radial degree')
    xyz=np.array([[0.,0.,0.],[1.,.2,0.],[3.,.5,.1],[3.4,-.4,.2]])
    _,g,h=field.cartesian_jet(xyz);step=1e-4;dx=np.eye(xyz.size)*step
    fdg=np.array([(field((xyz.ravel()+v).reshape(1,-1,3))[0]
                   -field((xyz.ravel()-v).reshape(1,-1,3))[0])/(2*step)for v in dx])*.529177210903
    fdh=np.array([(field.cartesian_jet((xyz.ravel()+v).reshape(-1,3))[1]
                   -field.cartesian_jet((xyz.ravel()-v).reshape(-1,3))[1])/(2*step)for v in dx]).T*.529177210903
    np.testing.assert_allclose(g,fdg,atol=2e-11)
    np.testing.assert_allclose(h,fdh,atol=2e-11)
    restored=BoundedInterfragmentCouplings.from_dict(field.to_dict())
    assert restored.potential_id==field.potential_id
    with pytest.raises(ValueError,match='distinct primitives'):
        BoundedInterfragmentCouplings(((0,1),(0,2),(0,3),(0,4)),(0,1,2,3),
            ((0,1,2,3),),np.array([1.]),'four primitives are not ZAFF3')


def test_symmetry_averages_products_without_losing_contact_correlations():
    pairs=((0,2),(1,2))
    terms,orbits=BoundedInterfragmentCouplings.symmetry_terms(pairs,((0,1,2),(1,0,2)),4)
    coefficient=np.linspace(-.01,.02,len(terms))
    field=BoundedInterfragmentCouplings(pairs,(0,1),terms,coefficient,
        'supplied permutation group',primitive_orbits=orbits)
    xyz=np.array([[0.,0.,0.],[1.,.2,0.],[3.,.7,.3]])
    np.testing.assert_allclose(field(xyz[None]),field(xyz[[1,0,2]][None]),atol=1.e-15)
    _,g,h=field.cartesian_jet(xyz);dx=np.eye(9)*1.e-4
    fdg=np.array([(field((xyz.ravel()+v).reshape(1,3,3))[0]
                   -field((xyz.ravel()-v).reshape(1,3,3))[0])/(2.e-4)for v in dx])*.529177210903
    fdh=np.array([(field.cartesian_jet((xyz.ravel()+v).reshape(3,3))[1]
                   -field.cartesian_jet((xyz.ravel()-v).reshape(3,3))[1])/(2.e-4)for v in dx]).T*.529177210903
    np.testing.assert_allclose(g,fdg,atol=1.e-11)
    np.testing.assert_allclose(h,fdh,atol=1.e-11)
    assert BoundedInterfragmentCouplings.from_dict(field.to_dict()).potential_id==field.potential_id


def test_fragment_tangent_keeps_rigid_motion_and_removes_bond_stretch():
    xyz=np.array([[[0.,0.,0.],[1.,0.,0.],[4.,0.,0.]]])
    frame=rigid_fragment_tangent_frames(xyz,([0,1],[2]))[0]
    assert frame.shape==(8,9)  # linear fragment: five; atom: three
    np.testing.assert_allclose(frame@frame.T,np.eye(8),atol=1e-14)
    stretch=np.array([[-1.,0.,0.],[1.,0.,0.],[0.,0.,0.]]).ravel()
    np.testing.assert_allclose(frame@stretch,0.,atol=1e-14)


def test_external_control_targets_do_not_select_native_basis_or_coefficients():
    from matrix_architect.capture_native_fit import select_native_interfragment_residual
    points=np.array([[2.,.3,.4],[2.5,-.4,.6],[3.,.7,-.2],[3.5,-.5,.3],[4.,.2,-.6],[4.5,.3,.2]])
    xyz=np.array([[[0.,0.,0.],[1.,0.,0.],p]for p in points])
    e=np.exp(-np.sum(points**2,axis=1)/8.)*.001
    g=np.zeros_like(xyz);g[:,2]=(-points/4.)*e[:,None]*.529177210903;g[:,0]=-g[:,2]
    kwargs=dict(pairs=((0,2),(1,2)),pair_groups=(0,1),validation_indices=np.array([5]),
        gradient_directions=rigid_fragment_tangent_frames(xyz,([0,1],[2])),
        observation_weights=np.ones(6),provenance='independent excluded targets',
        coupling_orders=(2,),regularizations=(.01,.1),calibration_indices=(0,1))
    a,b,report=select_native_interfragment_residual(xyz,e,g.reshape(6,-1),**kwargs)
    e[5]+=100.;g[5]+=10.
    c,d,changed=select_native_interfragment_residual(xyz,e,g.reshape(6,-1),**kwargs)
    np.testing.assert_array_equal(a.coefficients_hartree,c.coefficients_hartree)
    np.testing.assert_array_equal(b.coefficients_hartree,d.coefficients_hartree)
    assert report['selection']==changed['selection']
    assert report['radial_calibration_indices']==[0,1]
    assert report['cv_configuration_indices']==[2,3,4]
    assert not report['radial_replacement_in_model_selection']
    assert not report['qualified']
