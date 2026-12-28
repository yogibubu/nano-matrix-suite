from types import SimpleNamespace
import numpy as np
import pytest
from matrix_gf.mixed_reference import equivalent_non_xh_stretch_reference


def definition(symbols,xyz):
    return SimpleNamespace(point_group='C1',reference_coordinates_angstrom=xyz,
        primitives=tuple(SimpleNamespace(identifier=f'R{i}',function='R',atoms=(1,i+1))for i in range(1,len(symbols))))


def test_two_three_four_equivalent_non_xh_stretches():
    for count in (2,3,4):
        if count==2:xyz=np.array([[0,0,0],[1.,1.,0],[-1.,1.,0]])
        elif count==3:xyz=np.array([[0,0,.4],[1.,0,0],[-.5,np.sqrt(3)/2,0],[-.5,-np.sqrt(3)/2,0]])
        else:xyz=np.array([[0,0,0],[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])
        symbols=('S',)+('O',)*count
        d=definition(symbols,xyz);permutation=(1,)+tuple(range(3,count+2))+(2,)
        out=equivalent_non_xh_stretch_reference(d,np.eye(count),symbols,atom_permutations=(permutation,))
        assert len(out['equivalent_non_xh_groups'])==1
        np.testing.assert_allclose(out['rows'][0],np.ones(count)/np.sqrt(count))
        assert np.linalg.matrix_rank(out['rows'])==count
        assert not out['force_field_used_for_combinations']


def test_equivalent_xh_stretches_remain_primitive():
    symbols=('O','H','H');d=definition(symbols,[[0,0,0],[1,1,0],[-1,1,0]])
    out=equivalent_non_xh_stretch_reference(d,np.eye(2),symbols,atom_permutations=((1,3,2),))
    np.testing.assert_array_equal(out['rows'],np.eye(2))
    assert out['equivalent_non_xh_groups']==[]


def test_topological_equivalence_alone_is_insufficient():
    d=definition(('S','O','O'),[[0,0,0],[1,1,0],[-1,2,0]])
    with pytest.raises(ValueError,match='geometry'):
        equivalent_non_xh_stretch_reference(d,np.eye(2),('S','O','O'),atom_permutations=((1,3,2),))
