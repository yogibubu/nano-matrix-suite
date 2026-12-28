"""Reflection classification against atomic s/px/py/pz parity, without SCF."""
import numpy as np
import pytest
from matrix_apoc.orbital_reflection import orbital_reflection_character


def test_reflection_keeps_exact_and_approximate_parities_distinct():
    from pyscf import gto
    mol=gto.M(atom='O 0 0 0',basis='sto-3g',spin=2,unit='Bohr',verbose=0)
    rng=np.random.default_rng(42);points=rng.normal(size=(80,3))
    result=orbital_reflection_character(mol,np.eye(mol.nao_nr()),points_bohr=points,
        plane_origin_bohr=[0.,0.,0.],plane_normal=[0.,0.,1.])
    np.testing.assert_allclose(result['signed_reflection_character'],[1.,1.,1.,1.,-1.],atol=1e-14)
    mixed=np.eye(5);mixed[:,0]=np.array([np.sqrt(.6),0.,0.,0.,np.sqrt(.4)])
    result=orbital_reflection_character(mol,mixed,points_bohr=points,
        plane_origin_bohr=[0.,0.,0.],plane_normal=[0.,0.,1.])
    assert 0<result['parity_defect'][0]<.5
    assert not result['source_geometry_modified'] and not result['electronic_solve_performed']
    with pytest.raises(ValueError,match='normalized'):
        orbital_reflection_character(mol,mixed,points_bohr=points,plane_origin_bohr=[0.,0.,0.],plane_normal=[0.,0.,2.])
