import numpy as np
import pytest
from matrix_architect.native_local_field import NativeLocalField
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows,eckart_projected_b_matrix


class FrozenKernel:
    def value(self,xyz):
        x=xyz.ravel();u=np.array([x[0]+x[2]+.5*x[1]**2,x[1]])
        j=np.zeros((6,2));j[0,0]=j[2,0]=j[1,1]=1.;j[1,0]=x[1]
        h=np.zeros((6,6,2));h[1,1,0]=1.
        return u,j,h


def test_frozen_frame_local_jet_uses_declared_inverse_geometry():
    xyz=np.zeros((2,3));kernel=FrozenKernel();rigid=np.eye(6)[2:]
    g=np.array([.2,-.3,.7,0,0,0]);h=np.diag([2.,3.,4.,0,0,0])
    field=NativeLocalField.from_cartesian_jet(('H','H'),kernel,xyz,1.2,g,h,rigid_constraint_rows=rigid)
    # Geometry with native displacement q and fixed x[2:] has x0=q0-q1^2/2.
    _,j,hh=kernel.value(xyz)
    a=np.linalg.solve(np.vstack((j.T,rigid)),np.vstack((np.eye(2),np.zeros((4,2)))))
    b=-np.einsum('ia,ajk,jb,kc->ibc',a,hh.transpose(2,0,1),a,a)
    point=field(xyz)
    dg=point.gradient_hartree_per_bohr/BOHR_TO_ANGSTROM-g
    dh=point.hessian_hartree_per_bohr2/BOHR_TO_ANGSTROM**2-h
    np.testing.assert_allclose(a.T@dg,0.,atol=1e-14)
    np.testing.assert_allclose(a.T@dh@a+np.einsum('i,iab->ab',dg,b),0.,atol=1e-14)
    unconstrained=NativeLocalField.from_cartesian_jet(('H','H'),kernel,xyz,1.2,g,h)
    assert np.max(abs(a.T@(unconstrained(xyz).gradient_hartree_per_bohr/BOHR_TO_ANGSTROM-g)))>.1
    with pytest.raises(ValueError):
        NativeLocalField.from_cartesian_jet(('H','H'),kernel,xyz,1.2,g,h,rigid_constraint_rows=rigid[:2])


def test_rigid_constraints_and_projected_metric_are_mass_consistent():
    xyz=np.array([[0.,0.,0.],[1.,.2,0.],[.1,.8,.3]])
    mass=np.array([12.,1.,16.]);r=eckart_rigid_constraint_rows(xyz,mass)
    rng=np.random.default_rng(53);b=rng.normal(size=(3,9))
    bp=eckart_projected_b_matrix(b,mass,r);weights=np.repeat(mass,3)
    np.testing.assert_allclose(bp@(r.T/weights[:,None]),0.,atol=1e-14)
    # The six-row constraints and resulting horizontal metric ignore origin.
    np.testing.assert_allclose(eckart_rigid_constraint_rows(xyz+3.7,mass),r,atol=2e-14)
    assert np.linalg.eigvalsh((bp/weights)@bp.T).min()>0
