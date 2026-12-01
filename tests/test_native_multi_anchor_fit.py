"""A frozen native function is fitted once, then used without its source."""
from dataclasses import fields,MISSING,replace
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_architect.native_pic_field import NativePicField
from matrix_architect.asymptotic_pic import AsymptoticPicFactor,AsymptoticPicCorrection
from matrix_architect.native_multi_anchor_fit import (native_egh_observation_block,
    fit_native_observation_blocks,NativeObservationBlock,native_fit_basis_sha256)
from matrix_chem.primitive_coordinates import Primitive
from matrix_chem.primitive_force_field import PrimitiveMMForceField,PrimitiveFunctionalParameter
from matrix_chem import BOHR_TO_ANGSTROM


class SyntheticNonbonded:
    atomic_numbers=(1,1)
    charge_source='SYNTHETIC_TEST_ONLY'
    def __call__(self,xyz):
        return SimpleNamespace(total_energy=0.,total_gradient=np.zeros((2,3)),total=np.zeros((6,6)))


def parent():
    primitive=Primitive('bond',(0,1))
    parameter=PrimitiveFunctionalParameter('bond',(0,),'bond','morse',1.1,0.,.4,
        (('R0',1.1),('D',.2),('ALPHA',1.7)),'synthetic fixture',None)
    values={f.name:0 for f in fields(PrimitiveMMForceField) if f.default is MISSING and f.default_factory is MISSING}
    values.update(equilibrium_values=np.array([1.1]),coupling_reference_values=np.array([1.1]),primitive_hessian=np.eye(1),
        diagonal_force_constants=np.ones(1),typed_force_constants=np.ones(1),typed_equilibrium_values=np.array([1.1]),
        atomic_types=(),primitive_types=(),primitive_type_ids=('bond',),sparse_typed_hessian=np.eye(1),
        retained_couplings=(),coupling_alerts=(),torsion_fourier_parameters=(),functional_parameters=(parameter,))
    return NativePicField((primitive,),PrimitiveMMForceField(**values),SyntheticNonbonded())


def geometry(r):return np.array([[0.,0,0],[r,0,0]])


def test_joint_anchor_and_five_hessians_then_native_only_predictions(tmp_path):
    baseline=parent();factors=tuple((AsymptoticPicFactor(0,'inverse_distance',k),) for k in range(1,5))
    coefficients=np.array([.001,.003,-.002,.001])
    source=NativePicField(baseline.primitives,baseline.field,baseline.nonbonded_evaluator,
        corrections=tuple(AsymptoticPicCorrection(c,f) for c,f in zip(coefficients,factors)))
    first=np.zeros((6,1));first[3,0]=1.
    blocks=[];source_calls=0
    for i,r in enumerate([1.,1.3,.9,1.1,1.2,1.4,1.5]):
        point=source(geometry(r));source_calls+=1
        blocks.append(native_egh_observation_block(baseline,factors,geometry(r),name=('anchor_' if i<2 else 'IRC_H_')+str(i),
            source_sha256='a'*64,coordinate_id=f'q_{i}',first=first,
            target_energy=point.energy_hartree if i<2 else None,
            target_gradient=first.T@point.gradient_hartree_per_bohr/BOHR_TO_ANGSTROM if i<2 else None,
            target_hessian=first.T@point.hessian_hartree_per_bohr2@first/BOHR_TO_ANGSTROM**2,
            energy_tolerance=1e-9,gradient_tolerance=1e-9,hessian_tolerance=1e-9))
    samples=[geometry(r) for r in [1.04,1.17,1.36,1.47]]
    expected=[source(x) for x in samples];source=None
    fitted,report=fit_native_observation_blocks(baseline,factors,blocks,cache_directory=tmp_path/'fit')
    assert fitted is not None and report['calibration_passed']
    assert len(report['blocks'])==7 and len(blocks[-1].target)==1
    assert report['source_PES_required_after_fit'] is False
    assert fitted.nonbonded_evaluator is baseline.nonbonded_evaluator
    assert source_calls==7
    for x,point in zip(samples,expected):
        predicted=fitted(x)
        np.testing.assert_allclose(predicted.energy_hartree,point.energy_hartree,atol=1e-12)
        np.testing.assert_allclose(predicted.gradient_hartree_per_bohr,point.gradient_hartree_per_bohr,atol=1e-12)
        np.testing.assert_allclose(predicted.hessian_hartree_per_bohr2,point.hessian_hartree_per_bohr2,atol=1e-12)
    assert fitted.energy(geometry(20.))==pytest.approx(baseline.energy(geometry(20.)),abs=1e-15)
    assert (tmp_path/'fit'/'design.npy').is_file()
    assert report['physical_field_qualified'] is False


def test_nonstationary_geometry_curvature_is_retained():
    baseline=parent();factors=((AsymptoticPicFactor(0,'inverse_distance',2),),)
    r=1.3;first=np.zeros((6,1));first[3]=.2;second=np.zeros((6,1,1));second[3]=.7
    block=native_egh_observation_block(baseline,factors,geometry(r),name='curved',source_sha256='b'*64,
        coordinate_id='nonlinear_q',first=first,second=second,target_hessian=np.zeros((1,1)))
    h=1e-4
    energies=[baseline.energy(geometry(r+.2*q+.35*q*q)) for q in [-h,0.,h]]
    numerical=(energies[2]-2*energies[1]+energies[0])/h**2
    np.testing.assert_allclose(block.baseline,[numerical],atol=2e-8)


def test_only_available_entries_generate_rows():
    baseline=parent();factors=((AsymptoticPicFactor(0,'inverse_distance',2),),)
    target=np.full((6,6),np.nan);target[3,3]=.2
    block=native_egh_observation_block(baseline,factors,geometry(1.2),name='partial',source_sha256='c'*64,
        coordinate_id='Cartesian_A',target_hessian=target,source_kind='declared_model')
    assert block.target.shape==(1,)
    assert block.source_kind=='declared_model'
    with pytest.raises(ValueError,match='at least one'):
        native_egh_observation_block(baseline,factors,geometry(1.2),name='empty',source_sha256='c'*64,coordinate_id='q')


def test_incompatible_constraints_are_rejected(tmp_path):
    baseline=parent();factors=((AsymptoticPicFactor(0,'inverse_distance',2),),)
    basis=native_fit_basis_sha256(baseline,factors)
    a=NativeObservationBlock('a',np.ones((1,1)),np.array([1.]),np.zeros(1),np.array([.01]),basis,'d'*64,'q')
    b=replace(a,name='b',target=np.array([-1.]))
    field,report=fit_native_observation_blocks(baseline,factors,[a,b],cache_directory=tmp_path/'inconsistent')
    assert field is None and not report['calibration_passed']


def test_mixed_native_bases_cannot_be_silently_combined(tmp_path):
    baseline=parent();factors=((AsymptoticPicFactor(0,'inverse_distance',2),),)
    bad=NativeObservationBlock('a',np.ones((1,1)),np.ones(1),np.zeros(1),np.ones(1),'0'*64,'d'*64,'q')
    with pytest.raises(ValueError,match='same native basis'):
        fit_native_observation_blocks(baseline,factors,[bad],cache_directory=tmp_path/'bad')


def test_available_cubic_quartic_rows_are_native_model_differences():
    from matrix_architect.native_multi_anchor_fit import native_derivative_observation_block
    baseline=parent();factors=((AsymptoticPicFactor(0,'inverse_distance',3),),(AsymptoticPicFactor(0,'inverse_distance',4),))
    a=np.zeros((6,1));a[3,0]=1.;b=np.zeros((6,1,1))
    def chart(q):return geometry(1.1+q[0]),a,b
    block=native_derivative_observation_block(baseline,factors,chart,1,name='reference_F3_F4',source_sha256='e'*64,
        coordinate_id='bond_length_A',cubic={(0,0,0):0.},quartic={(0,0,0,0):0.},steps=(.002,.001))
    # inverse-distance u=d-d²/R0+...; d³ has F3=6, F4=-72/R0.
    np.testing.assert_allclose(block.design,[[6.,0.],[-72/1.1,24.]],atol=2e-7)
    np.testing.assert_allclose(block.baseline,[-6*.2*1.7**3,14*.2*1.7**4],atol=2e-7)


def test_fit_exports_a_portable_native_surface(tmp_path):
    from matrix_architect.native_pic_field import FrozenNativeNonbonded,load_native_pic_field
    baseline=parent()
    baseline=NativePicField(baseline.primitives,baseline.field,
        FrozenNativeNonbonded((1,1),((1,2),),np.zeros(2),dict(electrostatic=False,uff_vdw=False),'SYNTHETIC_TEST_ONLY'))
    factors=((AsymptoticPicFactor(0,'inverse_distance',2),),)
    block=native_egh_observation_block(baseline,factors,geometry(1.2),name='E',source_sha256='f'*64,
        coordinate_id='Cartesian_A',target_energy=baseline.energy(geometry(1.2))+.0001,energy_tolerance=1e-10)
    fitted,report=fit_native_observation_blocks(baseline,factors,[block],cache_directory=tmp_path/'portable')
    assert report['calibration_passed']
    saved=load_native_pic_field(tmp_path/'portable'/'fitted-native.json')
    np.testing.assert_allclose(saved.energy(geometry(1.3)),fitted.energy(geometry(1.3)),atol=1e-14)


def test_single_minimum_is_special_case_of_general_architect_fit(tmp_path):
    from matrix_architect import NativeReferencePoint,fit_native_reference_data
    baseline=parent();factors=((AsymptoticPicFactor(0,'inverse_distance',2),),)
    a=np.zeros((6,1));a[3,0]=1.;b=np.zeros((6,1,1))
    def chart(q):return geometry(1.1+q[0]),a,b
    point=NativeReferencePoint('minimum','minimum','a'*64,'q_A',1,chart,hessian=np.array([[.9]]))
    one,report=fit_native_reference_data(baseline,factors,[point],cache_directory=tmp_path/'minimum',hessian_tolerance=1e-9)
    assert one is not None and report['single_minimum_special_case']
    expected=one(geometry(1.25))
    # Additional available path data are handled by the identical fitting route.
    def other_chart(q):return geometry(1.25+q[0]),a,b
    path=NativeReferencePoint('IRC','path','b'*64,'q2_A',1,other_chart,
        hessian=a.T@expected.hessian_hartree_per_bohr2@a/BOHR_TO_ANGSTROM**2)
    several,report=fit_native_reference_data(baseline,factors,[point,path],cache_directory=tmp_path/'several',hessian_tolerance=1e-9)
    assert several is not None and not report['single_minimum_special_case']
    np.testing.assert_allclose(several.energy(geometry(1.32)),one.energy(geometry(1.32)),atol=1e-13)
    assert [p['role'] for p in report['reference_points']]==['minimum','path']
