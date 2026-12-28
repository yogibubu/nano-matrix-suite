"""Geometry-only ESALC-C profiles; run on an authorized compute host."""
import numpy as np
import pytest
from matrix_smith.hybrid_cartesian import build_hybrid_cartesian_completion
from matrix_smith.cartesian_blocks import symmetry_adapted_cartesian_basis
from matrix_chem.symmetry import MolecularSymmetry,SymmetryOperation


def regional_fixture():
    xyz=np.array([[0.,0.,-.6],[0.,1.8,3.6],[0.,0.,0.],[0.,0.,3.]])
    stable=np.zeros((1,12));stable[0,8]=-1.;stable[0,11]=1.
    return xyz,stable


@pytest.mark.parametrize('metric',['EUCLIDEAN','MASS_WEIGHTED'])
def test_regional_completion_preserves_prefix_and_derivatives(metric):
    xyz,stable=regional_fixture()
    plan=build_hybrid_cartesian_completion(xyz,stable,region_atoms_one_based=(1,2),metric=metric,
        masses=[1.,1.,16.,16.] if metric=='MASS_WEIGHTED' else None)
    assert plan.target_rank==6 and plan.external_mode_count==6
    assert plan.cartesian_b_rows.shape==(5,12)
    np.testing.assert_array_equal(plan.retained_b_rows,stable)
    np.testing.assert_allclose((plan.cartesian_b_rows*plan.inverse_metric_diagonal)@plan.cartesian_b_rows.T,
        np.eye(5),atol=2.e-12)
    np.testing.assert_allclose(plan.cartesian_values(xyz),0.,atol=1.e-14)
    step=1.e-5
    for axis in range(12):
        xp=xyz.copy();xm=xyz.copy();xp.flat[axis]+=step;xm.flat[axis]-=step
        np.testing.assert_allclose((plan.cartesian_values(xp)-plan.cartesian_values(xm))/(2*step),
            plan.cartesian_b_rows[:,axis],atol=2.e-10)
    # Independently certify the complete physical row span via SVD.
    all_rows=np.vstack((stable,plan.cartesian_b_rows))
    assert np.linalg.matrix_rank(all_rows,tol=1.e-8)==6
    translations=np.tile(np.eye(3),(4,1))
    np.testing.assert_allclose(all_rows@translations,0.,atol=1.e-12)


def test_metrics_are_explicit_and_default_is_mass_weighted():
    xyz,stable=regional_fixture()
    kwargs=dict(region_atoms_one_based=(1,2),masses=[1.,1.,16.,16.])
    default=build_hybrid_cartesian_completion(xyz,stable,**kwargs)
    explicit=build_hybrid_cartesian_completion(xyz,stable,metric='MASS_WEIGHTED',**kwargs)
    euclidean=build_hybrid_cartesian_completion(xyz,stable,region_atoms_one_based=(1,2),metric='EUCLIDEAN')
    np.testing.assert_array_equal(default.cartesian_b_rows,explicit.cartesian_b_rows)
    assert default.metric=='MASS_WEIGHTED' and euclidean.metric=='EUCLIDEAN'
    # The metric differs, while both complete the same physical tangent.
    _,_,vm=np.linalg.svd(np.vstack((stable,default.cartesian_b_rows)),full_matrices=False)
    _,_,ve=np.linalg.svd(np.vstack((stable,euclidean.cartesian_b_rows)),full_matrices=False)
    np.testing.assert_allclose(vm.T@vm,ve.T@ve,atol=2.e-12)
    assert not np.allclose(default.cartesian_b_rows.T@default.cartesian_b_rows,
                           euclidean.cartesian_b_rows.T@euclidean.cartesian_b_rows)


def test_invalid_metric_mass_region_and_external_prefix_fail():
    xyz,stable=regional_fixture()
    with pytest.raises(ValueError,match='explicit atom masses'):
        build_hybrid_cartesian_completion(xyz,stable,region_atoms_one_based=(1,2))
    with pytest.raises(ValueError,match='distinct valid'):
        build_hybrid_cartesian_completion(xyz,stable,region_atoms_one_based=(1,1),metric='EUCLIDEAN')
    with pytest.raises(ValueError,match='external rigid motion'):
        build_hybrid_cartesian_completion(xyz,np.eye(12)[:1],region_atoms_one_based=(1,2),metric='EUCLIDEAN')
    with pytest.raises(ValueError,match='cannot complete'):
        build_hybrid_cartesian_completion(xyz,stable,region_atoms_one_based=(1,),metric='EUCLIDEAN')


def test_global_c3_retains_complete_real_e_subspace():
    coords=[np.zeros(3)];rotations=[];permutations=[]
    for k in range(3):
        angle=2*np.pi*k/3;c=np.cos(angle);s=np.sin(angle)
        coords.append(np.array([c,s,.5]))
        rotations.append(np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]]))
        permutations.append((1,)+tuple(2+(i-k)%3 for i in range(3))+tuple(5+(i-k)%3 for i in range(3)))
    for k in range(3):
        angle=2*np.pi*k/3+.34
        coords.append(np.array([1.4*np.cos(angle),1.4*np.sin(angle),-.7]))
    operations=tuple(SymmetryOperation(label=label,rotation=tuple(map(tuple,rotation)),permutation=permutation,
                                      max_deviation=0.)
                     for label,rotation,permutation in zip(('E','C3z^1','C3z^2'),rotations,permutations))
    symmetry=MolecularSymmetry(point_group='C3',operations=operations,atom_classes=((1,),(2,3,4),(5,6,7)),
                               max_deviation=0.,mean_deviation=0.)
    basis=symmetry_adapted_cartesian_basis(('N','C','C','C','H','H','H'),np.asarray(coords),
                                          symmetry=symmetry,frame_axes_global=np.eye(3))
    assert basis.metric=='EUCLIDEAN' and basis.target_rank==15 and basis.external_mode_count==6
    assert sorted(len(subspace.column_indices) for subspace in basis.irrep_subspaces)==[5,10]
    for subspace in basis.irrep_subspaces:
        assert len(subspace.column_indices)%subspace.dimension==0
    assert basis.orthonormality_residual<1.e-10 and basis.projector_residual<1.e-10
