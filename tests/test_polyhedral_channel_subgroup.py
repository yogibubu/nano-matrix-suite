"""Cyclic channel subgroups use certified geometry, not operation names."""
from itertools import permutations
import numpy as np
import pytest
from matrix_chem.symmetry import certified_cyclic_operation_subgroup
from matrix_smith.models import GICPointGroupOperation
from matrix_smith.definition_io import _apply_symmetry_group_limit


def tetrahedral_operations(rotation=None):
    x=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],float)
    if rotation is not None:x=x@rotation.T
    return tuple(GICPointGroupOperation('E' if perm==(0,1,2,3) else f'Td_{i}',
        tuple(map(tuple,np.linalg.lstsq(x,x[list(perm)],rcond=None)[0].T)),
        tuple(j+1 for j in perm)) for i,perm in enumerate(permutations(range(4))))


@pytest.mark.parametrize('suffix,count',[('',3),('V',6)])
def test_tetrahedral_cyclic_subgroup_is_closed_and_certified(suffix,count):
    full=tetrahedral_operations();selected=certified_cyclic_operation_subgroup(full,3,suffix)
    assert len(selected)==count
    for a in selected:
        assert any(a.permutation==b.permutation and np.allclose(a.rotation,b.rotation) for b in full)
        for b in selected:
            assert any(np.allclose(np.array(a.rotation)@b.rotation,c.rotation,atol=1e-12) for c in selected)
    group,other=_apply_symmetry_group_limit('Td',full,'C3'+suffix.lower())
    assert group=='C3'+suffix.lower() and len(other)==count


def test_arbitrary_orientation_uses_the_same_certified_subgroup():
    from scipy.spatial.transform import Rotation
    r=Rotation.from_rotvec([.3,.2,-.1]).as_matrix()
    a=certified_cyclic_operation_subgroup(tetrahedral_operations(),3,'V')
    b=certified_cyclic_operation_subgroup(tetrahedral_operations(r),3,'V')
    assert [op.permutation for op in a]==[op.permutation for op in b]
    for first,second in zip(a,b):np.testing.assert_allclose(second.rotation,r@first.rotation@r.T,atol=2e-12)


def test_uncertified_horizontal_reflection_is_not_invented():
    with pytest.raises(ValueError,match='no certified'):
        certified_cyclic_operation_subgroup(tetrahedral_operations(),3,'H')


def test_horizontal_subgroup_contains_the_complete_improper_coset():
    ops=[]
    for reflected in (False,True):
        for k in range(3):
            angle=2*np.pi*k/3;c,s=np.cos(angle),np.sin(angle)
            r=np.array([[c,-s,0.],[s,c,0.],[0.,0.,-1. if reflected else 1.]])
            ops.append(GICPointGroupOperation(f'certified_{reflected}_{k}',tuple(map(tuple,r)),tuple((i+k)%3+1 for i in range(3))))
    selected=certified_cyclic_operation_subgroup(ops,3,'H')
    assert len(selected)==6
    for a in selected:
        for b in selected:
            assert any(np.allclose(np.array(a.rotation)@b.rotation,c.rotation,atol=1e-12) for c in selected)
