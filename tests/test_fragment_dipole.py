import numpy as np
from scipy.spatial.transform import Rotation
from matrix_zaff.fragment_dipole import FragmentDipoleInteraction, BOHR_A


def model():
    xyz=np.array([[0.,0.,0.],[.9,0.,0.],[0.,.8,0.],[4.,.5,.2],[4.9,.5,.2]])
    f=FragmentDipoleInteraction.from_references(xyz,([0,1,2],[3,4]),[16.,1.,1.,16.,1.],
        [[.2,.4,0.],[.5,0.,0.]],[10.,8.],provenance='independent synthetic neutral dipoles')
    return xyz,f


def test_fragment_dipole_matches_resident_tensor_and_has_no_monopoles():
    from matrix_zaff.polarization import _dipole_tensor
    xyz,f=model();x=xyz/BOHR_A;r=f.center_weights@x;mu=f.dipole_weights@x
    expected=-mu[0]@_dipole_tensor(r,10.,8.,.39)@mu[1]
    np.testing.assert_allclose(f(xyz[None]),[expected],atol=1e-15)
    np.testing.assert_allclose(f.dipole_weights.sum(axis=1),0.,atol=1e-15)
    restored=FragmentDipoleInteraction.from_dict(f.to_dict())
    assert restored.potential_id==f.potential_id


def test_fragment_dipole_full_cartesian_derivatives_and_covariance():
    xyz,f=model();e,g,h=f.cartesian_jet(xyz)
    step=1e-4;displacements=np.eye(xyz.size)*step
    energies=lambda d:f((xyz.ravel()+d).reshape(1,-1,3))[0]
    fdg=np.array([(energies(d)-energies(-d))/(2*step) for d in displacements])*BOHR_A
    fdh=np.array([(f.cartesian_jet((xyz.ravel()+d).reshape(-1,3))[1]-
                    f.cartesian_jet((xyz.ravel()-d).reshape(-1,3))[1])/(2*step)
                   for d in displacements]).T*BOHR_A
    np.testing.assert_allclose(g,fdg,atol=1e-11,rtol=1e-6)
    np.testing.assert_allclose(h,fdh,atol=1e-11,rtol=1e-6)
    rot=Rotation.from_rotvec([.4,-.2,.7]).as_matrix()
    er,gr,hr=f.cartesian_jet(xyz@rot+[2.,-3.,1.])
    np.testing.assert_allclose(er,e,atol=1e-15)
    np.testing.assert_allclose(gr.reshape(-1,3),g.reshape(-1,3)@rot,atol=1e-14)
    # At large separation doubling R gives the permanent-dipole R^-3 law.
    center_a=np.average(xyz[:3],axis=0,weights=[16.,1.,1.])
    center_b=np.average(xyz[3:],axis=0,weights=[16.,1.]);direction=center_b-center_a
    far=xyz.copy();far[3:]+=999*direction
    farther=xyz.copy();farther[3:]+=1999*direction
    np.testing.assert_allclose(f(far[None])/f(farther[None]),[8.],rtol=1e-10)
