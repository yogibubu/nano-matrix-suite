"""A saddle is not converted to a minimum during native initialization."""
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_architect import (build_native_reference_seed, NativeReferencePoint,
    fit_native_reference_data)
from matrix_architect.asymptotic_pic import AsymptoticPicFactor
from matrix_architect.native_pic_field import FrozenNativeNonbonded
from matrix_chem.primitive_coordinates import Primitive
from matrix_chem import BOHR_TO_ANGSTROM


def seed():
    prior=SimpleNamespace(d_e_hartree=.2,r0_angstrom=1.1,alpha_per_angstrom=1.7,source='test physical prior')
    nb=FrozenNativeNonbonded((1,1),((1,2),),np.zeros(2),dict(electrostatic=False,uff_vdw=False),'TEST')
    return build_native_reference_seed((Primitive('bond',(0,1)),),np.array([[0.,0,0],[1.1,0,0]]),{(0,1):prior},nb)


def test_seed_uses_original_inverse_power_form_without_hessian():
    field=seed();assert field.field.functional_parameters[0].form=='inverse_power_stretch'
    assert field.metadata['seed_uses_reference_hessian'] is False
    assert np.isfinite(field(np.array([[0.,0,0],[1.3,0,0]])).energy_hartree)


def test_minimum_saddle_and_path_use_same_fit_and_keep_negative_curvature(tmp_path):
    parent=seed();a=np.zeros((6,1));a[3]=1.;b=np.zeros((6,1,1))
    factors=tuple((AsymptoticPicFactor(0,'native',k),) for k in range(1,5))
    points=[]
    for name,role,r,target in [('minimum','minimum',1.,.5),('TS','transition_state',1.1,-.2),('IRC','path',1.2,.1)]:
        def chart(q,r=r):return np.array([[0.,0,0],[r+q[0],0,0]]),a,b
        points.append(NativeReferencePoint(name,role,'a'*64,name,1,chart,hessian=np.array([[target]])))
    fitted,report=fit_native_reference_data(parent,factors,points,cache_directory=tmp_path/"fit",
                                           hessian_tolerance=1e-9)
    assert fitted is not None and report['calibration_passed']
    for p in points:
        x,_,_=p.coordinate_map(np.zeros(1))
        np.testing.assert_allclose(a.T@fitted(x).hessian_hartree_per_bohr2@a/BOHR_TO_ANGSTROM**2,p.hessian,atol=1e-9)
    assert report['reference_points'][1]['role']=='transition_state'


def test_missing_physical_radial_prior_is_rejected():
    with pytest.raises(ValueError,match='physical catalogue prior'):
        build_native_reference_seed((Primitive('bond',(0,1)),),np.array([[0.,0,0],[1.,0,0]]),{},seed().nonbonded_evaluator)
