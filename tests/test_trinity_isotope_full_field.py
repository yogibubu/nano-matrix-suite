"""Full isotope transport must preserve the entire polynomial and all modes."""
from itertools import permutations
import json
from math import factorial

import numpy as np
import pytest

from matrix_rovib.isotopic_cubic import isotopic_masses_amu
from matrix_rovib.vibin import modes_from_hessian
from matrix_trinity.isotope_field import transform_isotope_field, transform_isotope_field_request


def field(saddle=False):
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [-.2, .9, 0.]])
    symbols = ['O', 'H', 'H']
    masses = isotopic_masses_amu(symbols)
    _, modes = modes_from_hessian(masses, np.eye(9)[np.tril_indices(9)], xyz)
    D = modes.reshape(3, 9) * np.sqrt(np.repeat(masses, 3))[None, :]
    h = D.T @ np.diag([-.01 if saddle else .01, .02, .03]) @ D
    rng = np.random.default_rng(105)
    tensors = {2: h}
    for rank in (3, 4):
        values = rng.normal(size=(9,) * rank)
        tensors[rank] = sum(values.transpose(p) for p in permutations(range(rank))) / factorial(rank)
    return symbols, xyz, tensors


@pytest.mark.parametrize('saddle', [False, True])
def test_full_polynomial_preserved_in_every_isotope_frame(saddle):
    symbols, xyz, tensors = field(saddle)
    for substitutions in ({}, {2: 2}, {1: 18, 3: 2}):
        result = transform_isotope_field(symbols, xyz, tensors,
                                        substitutions=substitutions, coverage='complete_tensor')
        assert set(result.derivatives) == {2, 3, 4}
        assert len(result.frequencies_cm1) == 3
        assert sum(result.frequencies_cm1 < 0) == int(saddle)
        q = np.array([.013, -.021, .017])
        x = result.cartesian_per_normal @ q
        for rank, source in tensors.items():
            left, right = source, result.derivatives[rank]
            for _ in range(rank):
                left = np.tensordot(left, x, axes=(0, 0))
                right = np.tensordot(right, q, axes=(0, 0))
            assert right == pytest.approx(left, rel=1e-11, abs=1e-18)
        assert np.max(np.abs(result.derivatives[4][0, 1, :, :])) > 0


def test_rejects_semidiagonal_or_unqualified_source():
    symbols, xyz, tensors = field()
    with pytest.raises(ValueError, match='coverage'):
        transform_isotope_field(symbols, xyz, tensors, coverage='semidiagonal')
    tensors[3] = np.zeros((9, 9))
    with pytest.raises(ValueError, match='complete Cartesian'):
        transform_isotope_field(symbols, xyz, tensors, coverage='complete_tensor')


def test_keymaker_request_retains_model_qualification_and_f4(tmp_path):
    from matrix_gui.keymaker_cli import run
    symbols, xyz, tensors = field(True)
    np.savez(tmp_path/'field.npz', symbols=np.array(symbols), coordinates_angstrom=xyz,
             **{f'F{k}': v for k,v in tensors.items()})
    request = tmp_path/'request.json'
    request.write_text(json.dumps({'field':'field.npz', 'coverage':'explicit_zero_model',
                                  'isotopologues':{'parent':{}, 'D':{'2':2}}, 'output_dir':'result'}))
    assert run(['--trinity-isotope-field-request', str(request)]) == 0
    manifest=json.loads((tmp_path/'result/isotope_fields.json').read_text())
    assert manifest['coverage'] == 'explicit_zero_model'
    assert manifest['orders'] == [2,3,4]
    assert manifest['mode_selection'] == 'all'
    for name in ('parent','D'):
        with np.load(tmp_path/f'result/{name}.npz') as out:
            assert out['F4'].shape == (3,)*4
            assert out['frequencies_cm1'][0] < 0
    forbidden = json.loads(request.read_text()); forbidden['exclude_modes']=[1]
    request.write_text(json.dumps(forbidden))
    with pytest.raises(ValueError, match='exactly'):
        transform_isotope_field_request(request)


def test_rigid_motion_completion_recovers_exact_invariant_cubic_and_quartic():
    """A zero rigid-rotation complement fails this exact BO polynomial check."""
    from matrix_trinity.isotope_field import cartesian_derivatives_from_normal_field
    from matrix_chem import BOHR_TO_ANGSTROM
    xyz = np.array([[0.,0.,0.],[1.2,0.,0.],[.2,1.1,0.],[.3,.4,1.]])
    masses = isotopic_masses_amu(['C','O','N','H'])
    coords = xyz / float(BOHR_TO_ANGSTROM)
    dimension=12
    h=np.zeros((dimension,)*2);f3=np.zeros((dimension,)*3);f4=np.zeros((dimension,)*4)
    for a in range(4):
        for b in range(a):
            C=np.zeros((3,dimension));C[:,3*a:3*a+3]=np.eye(3);C[:,3*b:3*b+3]=-np.eye(3)
            B=2*(coords[a]-coords[b])@C;S=2*C.T@C;k=.001*(1+a+b)
            h+=k*np.outer(B,B)
            f3+=k*(np.einsum('i,jk->ijk',B,S)+np.einsum('j,ik->ijk',B,S)+np.einsum('k,ij->ijk',B,S))
            f4+=k*(np.einsum('ij,kl->ijkl',S,S)+np.einsum('ik,jl->ijkl',S,S)+np.einsum('il,jk->ijkl',S,S))
    w,modes=modes_from_hessian(masses,h[np.tril_indices(dimension)],xyz)
    D=modes.reshape(6,dimension).T/np.sqrt(np.repeat(masses,3))[:,None]
    normal={}
    for rank,tensor in [(3,f3),(4,f4)]:
        for axis in range(rank):
            tensor=np.moveaxis(np.tensordot(tensor,D,axes=(axis,0)),-1,axis)
        normal[rank]=tensor
    recovered=cartesian_derivatives_from_normal_field(normal,modes,masses,
                       coordinates_angstrom=xyz,hessian_cartesian=h)
    np.testing.assert_allclose(recovered[3],f3,rtol=1e-10,atol=1e-13)
    np.testing.assert_allclose(recovered[4],f4,rtol=1e-10,atol=1e-13)


def test_keymaker_accepts_parent_normal_archive_and_completes_rotations(tmp_path):
    symbols,xyz,tensors=field()
    masses=isotopic_masses_amu(symbols)
    _,modes=modes_from_hessian(masses,tensors[2][np.tril_indices(9)],xyz)
    np.savez(tmp_path/'normal.npz',symbols=np.array(symbols),coordinates_angstrom=xyz,
             masses_amu=masses,normal_modes_mw=modes,hessian_cartesian=tensors[2],
             F3=np.zeros((3,)*3),F4=np.zeros((3,)*4))
    request=tmp_path/'request.json'
    request.write_text(json.dumps({'field':'normal.npz','coverage':'complete_tensor',
                                  'isotopologues':{'D':{'2':2}},'output_dir':'out'}))
    manifest=json.loads(transform_isotope_field_request(request).read_text())
    assert manifest['source_representation']=='parent_normal_with_rigid_motion_completion'
    with np.load(tmp_path/'out/D.npz') as target:
        assert target['F4'].shape==(3,)*4
