"""No-QM tests of metric and rigid-frame invariance of state comparison."""
import numpy as np
import pytest

pyscf = pytest.importorskip('pyscf')
from pyscf import gto
from pyscf.tools import molden
from matrix_apoc.state import StateFingerprint, fingerprint_overlap
from matrix_apoc.transition_overlap import ao_rotation


def source(tmp_path, name, mol):
    path = tmp_path / (name + '.molden')
    molden.from_mo(mol, str(path), np.eye(mol.nao_nr()),
                   ene=np.arange(mol.nao_nr(), dtype=float), occ=np.zeros(mol.nao_nr()))
    return str(path)


def state(matrix, path):
    return StateFingerprint(1, matrix.reshape(-1), 'orca-tda-transition-density-ao', source=path)


@pytest.mark.parametrize('cart', [False, True])
def test_rigid_rotation_translation_and_phase(tmp_path, cart):
    mol = gto.M(atom='O 0 0 0; H .8 .1 .6; H -.6 .3 .7', basis='cc-pvdz', cart=cart, verbose=0)
    axis = np.array([.3, -.7, .4]); axis /= np.linalg.norm(axis)
    cross = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    rotation = np.eye(3) + np.sin(1.1)*cross + (1-np.cos(1.1))*(cross@cross)
    moved = mol.set_geom_(mol.atom_coords()@rotation + [2.,-.7,1.3],unit='Bohr',inplace=False)
    rng = np.random.default_rng(37)
    density = rng.normal(size=(mol.nao_nr(),mol.nao_nr()))
    transform = ao_rotation(mol,rotation)
    rotated = transform @ density @ transform.T
    first, second = source(tmp_path,'original',mol), source(tmp_path,'rotated',moved)
    score, phase = fingerprint_overlap(state(density,first), state(rotated,second))
    assert score == pytest.approx(1, abs=2e-8)
    assert phase == 1
    score, phase = fingerprint_overlap(state(density,first), state(-rotated,second))
    assert score == pytest.approx(1, abs=2e-8)
    assert phase == -1


def test_metric_not_euclidean_and_state_discrimination(tmp_path):
    mol = gto.M(atom='O 0 0 0; H .8 0 .6; H -.6 0 .7',basis='cc-pvdz',verbose=0)
    path = source(tmp_path,'reference',mol)
    s = mol.intor('int1e_ovlp')
    vals, vectors = np.linalg.eigh(s)
    orth = (vectors / np.sqrt(vals)) @ vectors.T
    a = np.outer(orth[:,0],orth[:,1])
    b = np.outer(orth[:,0],orth[:,2])
    assert fingerprint_overlap(state(a,path),state(a,path))[0] == pytest.approx(1)
    assert fingerprint_overlap(state(a,path),state(b,path))[0] < 1e-10
    assert abs(np.dot(a.ravel(),b.ravel())) / (np.linalg.norm(a)*np.linalg.norm(b)) > 1e-4


def test_independent_analytic_p_rotation():
    mol = gto.M(atom='He 0 0 0',basis='cc-pvdz',verbose=0)
    angle = .63
    rotation = np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    transform = ao_rotation(mol,rotation)
    shell = next(i for i in range(mol.nbas) if mol.bas_angular(i) == 1)
    start = mol.ao_loc_nr()[shell]
    np.testing.assert_allclose(transform[start:start+3,start:start+3],rotation.T,atol=1e-12)


def test_cross_basis_and_missing_source(tmp_path):
    atoms = 'O 0 0 0; H .8 0 .6; H -.6 0 .7'
    small = gto.M(atom=atoms,basis={a:[[0,[1.,1.]]] for a in ('O','H')},verbose=0)
    large = gto.M(atom=atoms,basis={a:[[0,[1.,1.]],[1,[.6,1.]]] for a in ('O','H')},verbose=0)
    a, b = np.zeros((small.nao_nr(),)*2), np.zeros((large.nao_nr(),)*2)
    a[0,0] = b[0,0] = 1
    first, second = source(tmp_path,'small',small), source(tmp_path,'large',large)
    assert fingerprint_overlap(state(a,first),state(b,second))[0] == pytest.approx(1, abs=1e-10)
    with pytest.raises(FileNotFoundError, match='orbital source'):
        fingerprint_overlap(state(a,first),state(b,str(tmp_path/'absent.molden')))
