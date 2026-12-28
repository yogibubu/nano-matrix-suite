from types import SimpleNamespace as NS
import numpy as np
import pytest
from matrix_gf.mixed_reference import select_chemical_local_coordinates, build_chemical_mixed_gf_reference

def definition(primitives):
    return NS(primitives=[NS(function=f,atoms=a,identifier=str(i),semantic_type='')
                          for i,(f,a) in enumerate(primitives)],pseudo_bonds=())

def test_terminal_bonds_of_any_element_and_unique_rotor():
    d=definition([('R',(1,2)),('R',(2,3)),('R',(3,4)),('R',(2,5)),
                  ('D',(1,2,3,4)),('D',(5,2,3,4))])
    s=select_chemical_local_coordinates(d)
    assert s['indices']==[0,2,3,4]
    assert s['families']==['terminal_stretch']*3+['torsion']

def test_ring_dihedrals_are_not_independent_rotors_and_inversion_is_local():
    d=definition([('R',(1,2)),('R',(2,3)),('R',(3,1)),('R',(1,4)),
                  ('D',(4,1,2,3)),('U',(1,2,3,4))])
    assert select_chemical_local_coordinates(d)['indices']==[3,5]

def test_explicit_and_automatic_reuse_same_gf_and_keep_couplings():
    d=definition([('R',(1,2)),('R',(2,3))]);rows=np.eye(2)
    f=np.array([[2.,.2],[.2,3.]]);g=np.array([[1.,.1],[.1,1.]])
    a,s=build_chemical_mixed_gf_reference(f,g,rows,d)
    b,_=build_chemical_mixed_gf_reference(f,g,rows,d,explicit_local_indices=s['indices'])
    np.testing.assert_allclose(a.displacement,b.displacement)
    assert a.force_constants[0,1]==.2 and a.g_matrix[0,1]==.1
    with pytest.raises(ValueError,match='dependent'):
        select_chemical_local_coordinates(d,primitive_rows=np.ones((2,2)))


def test_explicit_order_is_preserved_for_operator_transport():
    d=definition([('R',(1,2)),('R',(2,3))])
    assert select_chemical_local_coordinates(d,explicit_local_indices=(1,0))['indices']==[1,0]
