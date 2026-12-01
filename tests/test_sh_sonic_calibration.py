import numpy as np
import pytest
from matrix_smith.sh_calibration import sonic_target,fit_diagonal_primitive_sh,coupled_primitive_reference


def test_sonic_target_congruence_has_exact_units_and_basis_covariance():
    from matrix_chem.structural_corrections import BOHR_TO_ANGSTROM
    h=np.diag([1.,2.,3.]);j=np.array([[1.,.2],[.1,1.],[.2,.4]])
    target=sonic_target(h,j)
    np.testing.assert_allclose(target,j.T@h@j/BOHR_TO_ANGSTROM**2)
    change=np.array([[2.,.3],[.1,.5]])
    np.testing.assert_allclose(sonic_target(h,j@change),change.T@target@change)


def test_diagonal_fit_reproduces_all_elements_not_just_spectrum():
    a=np.array([[1.,.2],[.1,1.],[.5,-.3]])
    target=a.T@(np.array([.2,.4,.6])[:,None]*a)
    k,h,audit=fit_diagonal_primitive_sh(a,target)
    assert audit['reproduced'] and not audit['production_enabled']
    np.testing.assert_allclose(h,target,rtol=1.e-10,atol=1.e-12)
    assert np.min(k)>=0.


def test_impossible_diagonal_is_rejected_and_coupling_is_explicit():
    a=np.eye(2);target=np.array([[2.,.7],[.7,1.]])
    _,_,audit=fit_diagonal_primitive_sh(a,target)
    assert not audit['reproduced']
    k,h,full=coupled_primitive_reference(a,target)
    assert full['reproduced'] and not full['production_enabled']
    np.testing.assert_allclose(h,target)
    assert k[0,1]==pytest.approx(.7)


def test_duplicated_primitives_do_not_change_feasible_hessian():
    a=np.array([[1.,.2],[.1,1.],[.5,-.3]])
    target=a.T@a
    for rows in (a,np.vstack((a,a))):
        _,h,audit=fit_diagonal_primitive_sh(rows,target)
        assert audit['reproduced']
        np.testing.assert_allclose(h,target,atol=1.e-10)


def test_incomplete_span_cannot_be_certified_even_with_couplings():
    _,_,audit=coupled_primitive_reference(np.array([[1.,0.]]),np.eye(2))
    assert not audit['reproduced']


def test_shared_parameter_minimax_has_known_solution():
    from matrix_smith.sh_calibration import fit_minimax_parameters
    k,audit=fit_minimax_parameters(np.array([[[1.]],[[.25]]]),np.array([[1.],[.5]]))
    assert k[0]==pytest.approx(4/3,abs=1.e-7)
    assert audit['maximum_training_error']==pytest.approx(1/3,abs=1.e-7)


def test_minimax_nonregression_keeps_a_previously_exact_case():
    from matrix_smith.sh_calibration import fit_minimax_parameters
    k,audit=fit_minimax_parameters(np.array([[[1.]],[[.25]]]),np.array([[1.],[.5]]),prevent_regression=True)
    assert abs(k[0]-1.)<2.e-5
    assert audit['constraint_violation']<1.e-7


def test_minimax_invalid_quadratics_rejected():
    from matrix_smith.sh_calibration import fit_minimax_parameters
    with pytest.raises(ValueError):fit_minimax_parameters(np.zeros((1,2,3)),np.zeros((1,2)))


def test_local_parameter_type_reversal_and_weak_oop():
    from dataclasses import replace
    from matrix_smith.models import GICPrimitive
    from matrix_smith.sh_parameters import primitive_parameter_key, checked_parameter_multipliers
    p=GICPrimitive('p','p','TORSION','D',(1,2,3,4))
    symbols=('H','C','N','H')
    assert primitive_parameter_key(p,symbols,set())==primitive_parameter_key(replace(p,atoms=p.atoms[::-1]),symbols,set())
    u=replace(p,function='U',family='OUT_OF_PLANE')
    assert primitive_parameter_key(u,symbols,{(1,2),(1,3)}).endswith('weak=1')
    for value in (0.,-1.,float('nan'),float('inf')):
        with pytest.raises(ValueError):checked_parameter_multipliers({'x':value})


def test_explicit_parameters_preserve_sparse_realization(tmp_path):
    from pathlib import Path
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section, read_enriched_xyz
    from matrix_fragments import write_fragment_build_section, write_interaction_center_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    from matrix_smith.primitive_hessian import build_primitive_sh
    from matrix_smith.oracle_contract_consumer import load_validated_oracle_candidate_pool
    from matrix_smith.sh_parameters import primitive_parameter_key
    root=Path(__file__).resolve().parents[1]
    path=tmp_path/'water.xyzin'
    preprocess_to_enriched_xyz(root/'packages/matrix-oracle/src/matrix_oracle/data/examples/water_dimer.xyz',path)
    write_fragment_build_section(path);write_validation_section(path);write_interaction_center_section(path)
    write_oracle_sonic_contract_from_xyzin(path)
    base=build_primitive_sh(path)
    pool=load_validated_oracle_candidate_pool(path)
    atoms=read_enriched_xyz(path).atoms
    keys={primitive_parameter_key(p,atoms,set(pool.contract.primary_topology.bonds)) for p in base.primitives}
    scaled=build_primitive_sh(path,parameter_multipliers={key:2. for key in keys})
    np.testing.assert_allclose(scaled.curvatures,2*base.curvatures)
    np.testing.assert_array_equal(scaled.b_matrix.data,base.b_matrix.data)
    assert not scaled.audit['parameter_calibration']['unfitted_types']
