"""Contracts at the external std2 / APOC / KEYMAKER boundary."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from matrix_apoc import ElectronicState, electronic_state_from_std2, follow_excited_state
from matrix_link import STD2Settings


@pytest.mark.parametrize('method,flag', [('stda',False),('stddft',True),('xstda',False),('xstddft',True)])
def test_std2_model_arguments(method, flag):
    args = STD2Settings(3, method=method, exact_exchange=.25).arguments()
    assert ('-rpa' in args) == flag
    assert ('-XsTD' in args) == method.startswith('x')
    assert args[-1] == '-f'
    assert args[args.index('-vectm') + 1] == '0'


def test_std2_rsh_rejects_global_exchange():
    with pytest.raises(ValueError, match='mutually exclusive'):
        STD2Settings(3, method='xstda', exact_exchange=.25, rsh_preset='CAMB3LYP').arguments()


@pytest.mark.parametrize('rpa', [False, True])
def test_std2_unrestricted_import_retains_cancelling_spin_channels(tmp_path, rpa):
    ground = ElectronicState(
        atomic_numbers=np.array([1,1]), coordinates_bohr=np.array([[0.,0.,0.],[0.,0.,2.]]),
        overlap_ao=np.eye(2), mo_coefficients=(np.eye(2),np.eye(2)),
        mo_occupations=(np.array([1.,0.]),np.array([1.,0.])),
    )
    molden = tmp_path/'reference.molden'; molden.write_text('bound reference')
    filename = 'unrs_a' if rpa else 'ucis_a'
    tag = 'urpa' if rpa else 'ucis'
    values = [1., -1., 1., -1.] if rpa else [1., -1.]
    raw = ('$tensor space dimension 2\n$current subspace dimension 1\n'
           f'$scfinstab {tag}\n$eigenpairs\n 1 eigenvalue = 0.1D+00\n'
           + ''.join(f'{v/10:.14f}'.replace('-0.', '-.') + 'D+01' for v in values)+'\n$end\n').encode()
    (tmp_path/filename).write_bytes(raw)
    result = {'schema':'matrix.link.std2.spectrum.v1',
              'state_vectors':{'path':filename,'sha256':hashlib.sha256(raw).hexdigest()},
              'request':{'molden_sha256':hashlib.sha256(molden.read_bytes()).hexdigest()},
              'transitions':[{'state_id':1,'excitation_energy_ev':2.7211,'oscillator_strength_length':0.}]}
    (tmp_path/'spectrum.json').write_text(json.dumps(result))
    state = electronic_state_from_std2(tmp_path, ground_state=ground).excited_states[0]
    np.testing.assert_allclose(state.transition_density_ao, 0.)
    assert len(state.transition_density_spin_ao) == 2
    phased = replace(state, state_id=7, transition_density_ao=-state.transition_density_ao,
                     transition_density_spin_ao=tuple(-x for x in state.transition_density_spin_ao))
    selected, match = follow_excited_state(state, [phased], np.eye(2))
    assert selected.state_id == 7
    assert match.overlap == pytest.approx(1.)
    assert match.phase == pytest.approx(-1.)


def test_std2_molden_loader_accepts_pyscf_separated_channels(monkeypatch,tmp_path):
    from pyscf import gto
    import matrix_pyscf
    from matrix_apoc.std2_adapter import _ground_from_std2_molden
    mol = gto.M(atom='H 0 0 0',basis='sto-3g',spin=1,verbose=0)
    monkeypatch.setattr(matrix_pyscf,'load_molden_wavefunction',lambda _: (
        mol,(np.array([-.5]),np.array([-.4])),(np.eye(1),np.eye(1)),
        (np.array([1.]),np.array([0.])),(['A'],['A']),(['ALPHA'],['BETA'])))
    state = _ground_from_std2_molden(tmp_path/'unused.molden')
    assert state.spin_channels == 2
    assert state.multiplicity == 2
    assert state.electron_count == 1


def test_std2_protocols_are_executable_and_owned():
    from matrix_core import load_keymaker_protocol_library
    import importlib
    library = load_keymaker_protocol_library()
    for suffix in ['spectrum','optimization','hessian']:
        item = library.resolve(f'link-std2-{suffix}.v1')
        assert callable(getattr(importlib.import_module(item.owner_api),item.action))
