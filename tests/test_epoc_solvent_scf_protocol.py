"""KEYMAKER emission, method selection, SCF owner contract and launch gates."""
from dataclasses import replace
import json

import numpy as np
import pytest

from matrix_apoc import ElectronicState, ApocSolvationIntegrals, apoc_solvation_source
from matrix_core import load_keymaker_protocol_library
from matrix_epoc import CPCMConfinement, NonequilibriumCPCM
from matrix_epoc.solvent_scf_protocol import (
    ElectronicSolvationStep, iterate_solvation, run_ellipsoidal_scf_protocol, REQUEST_SCHEMA,
)


@pytest.fixture
def system():
    xyz=np.array([[0.,0.,-.7],[0.,0.,.7]])
    state=ElectronicState(np.array([1,1]),xyz,np.eye(2),(np.eye(2),),(np.array([2.,0.]),))
    model=NonequilibriumCPCM.compile(CPCMConfinement(np.zeros(3),np.full(3,8.),np.eye(3),maximum_degree=1),
                                    static_dielectric=78.4,optical_dielectric=1.8)
    values=model.conductor.modal_values(xyz)
    integrals=np.zeros((len(model.conductor.modes),2,2))
    integrals[:,0,0]=values[0];integrals[:,1,1]=values[1]
    op=ApocSolvationIntegrals.bind(model,state,integrals,provenance='synthetic AO oracle')
    return model,state,op


def test_catalog_emits_exact_owner_method_and_basis_contract():
    library=load_keymaker_protocol_library()
    protocol=library.resolve_action('prediction_assignment','epoc.solvent_scf')
    assert protocol.protocol_id=='epoc-ellipsoidal-solvent-scf.v1'
    assert protocol.status=='approved'
    assert (protocol.owner_api,protocol.action)==('matrix_epoc.solvent_scf_protocol','run_ellipsoidal_scf_protocol')
    assert protocol.calculation_protocol=='solvation.state_specific_scf.v1'
    assert 'explicit' in protocol.backend_policy.lower()
    assert 'never a default requirement' in protocol.backend_policy


def test_method_independent_owner_loop(system):
    model,state,op=system
    def owner(v,previous):
        assert v.shape==(2,2)
        return ElectronicSolvationStep(state,-1.,True)
    result=iterate_solvation(model,op,state,owner)
    assert len(result.history)==2 and result.final_density_residual==0.
    assert result.frozen.reference==result.source
    assert result.free_energy_hartree < result.vacuum_energy_hartree


def test_frozen_reference_and_excited_state_continuity(system):
    model,state,op=system
    frozen=model.freeze(apoc_solvation_source(model,state,op))
    excited=replace(state,label='S1',density_matrices_ao=(np.eye(2),))
    def owner(v,previous):
        return ElectronicSolvationStep(excited,-.5,True,True,.99)
    result=iterate_solvation(model,op,excited,owner,frozen=frozen,excited_state=True)
    assert result.frozen is frozen
    assert result.source.state_id=='S1'
    assert all(h['state_overlap']==.99 for h in result.history)


@pytest.mark.parametrize('kind',['not_converged','missing_continuity','lost_state','bad_energy','different_state'])
def test_owner_gate_rejections(system,kind):
    model,state,op=system
    def owner(v,previous):
        return ElectronicSolvationStep(replace(state,label='wrong') if kind=='different_state' else state,
            np.nan if kind=='bad_energy' else -1.,kind!='not_converged',
            kind!='missing_continuity',.2 if kind=='lost_state' else .99)
    with pytest.raises(RuntimeError):
        iterate_solvation(model,op,state,owner,excited_state=True)


def test_nonconvergence_does_not_promote(system):
    model,state,op=system
    calls=0
    def owner(v,previous):
        nonlocal calls
        calls+=1
        density=np.diag([0.,2.]) if calls%2 else np.diag([2.,0.])
        return ElectronicSolvationStep(replace(state,density_matrices_ao=(density,)),-1.,True)
    with pytest.raises(RuntimeError,match='did not converge'):
        iterate_solvation(model,op,state,owner,maximum_iterations=2)


def request(tmp_path):
    return dict(schema=REQUEST_SCHEMA,backend='pyscf',electronic_method='RHF',basis='6-31g',
        mode='equilibrium_ground_state',molecule=dict(atoms=[['H',[0,0,-.37]],['H',[0,0,.37]]],
        unit='angstrom',charge=0,spin=0),cavity=dict(center_bohr=[0,0,0],semiaxes_bohr=[8,8,8],
        rotation=np.eye(3).tolist()),dielectrics=dict(static=78.4,optical=1.8),output_directory=str(tmp_path/'output'))


@pytest.mark.parametrize('method,backend,mode,xc',[('FCI','pyscf','equilibrium_ground_state',None),
    ('RHF','unknown','equilibrium_ground_state',None),('RKS','pyscf','equilibrium_ground_state',None),
    ('RHF','pyscf','vertical_absorption',None),('RHF','pyscf','equilibrium_ground_state','b3lyp')])
def test_unsupported_combinations_fail_before_calculation(tmp_path,method,backend,mode,xc):
    r=request(tmp_path);r.update(electronic_method=method,backend=backend,mode=mode)
    if xc is not None:r['xc']=xc
    path=tmp_path/'request.json';path.write_text(json.dumps(r))
    with pytest.raises(ValueError):run_ellipsoidal_scf_protocol(path)
    assert not (tmp_path/'output').exists()


def test_no_launch_without_authorization(tmp_path,monkeypatch):
    from matrix_core import CALCULATION_AUTHORIZATION_BUNDLE_ENV
    monkeypatch.delenv(CALCULATION_AUTHORIZATION_BUNDLE_ENV,raising=False)
    path=tmp_path/'request.json';path.write_text(json.dumps(request(tmp_path)))
    with pytest.raises(RuntimeError,match='authorization'):
        run_ellipsoidal_scf_protocol(path)
    assert not (tmp_path/'output').exists()


def test_keymaker_cli_dispatch_and_exclusive_action(tmp_path,monkeypatch,capsys):
    from matrix_gui import keymaker_cli
    import matrix_epoc.solvent_scf_protocol as owner
    path=tmp_path/'request.json';path.write_text('{}')
    called=[]
    monkeypatch.setattr(owner,'run_ellipsoidal_scf_protocol',lambda p: called.append(p) or {'accepted':True})
    assert keymaker_cli.run(['--epoc-solvent-scf',str(path)])==0
    assert called==[path]
    assert json.loads(capsys.readouterr().out)['accepted']
    assert keymaker_cli.run(['--epoc-solvent-scf',str(path),'--native-pes-variational',str(path)])==2


def test_analytic_ao_integrals_translated_rotated_cavity(system):
    from contextlib import nullcontext
    from matrix_epoc.solvent_scf_protocol import _ao_integrals
    _,state,_=system
    theta=.31
    rotation=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
    model=NonequilibriumCPCM.compile(CPCMConfinement(np.array([.2,-.1,.3]),np.array([7.,6.,5.]),rotation,maximum_degree=2),
                                    static_dielectric=78.4,optical_dielectric=1.8)
    xyz=state.coordinates_bohr
    class DiscreteAO:
        nao=2
        def with_common_orig(self,origin):return nullcontext()
        def intor_symmetric(self,name):return np.eye(2)
        def intor(self,name,comp):
            if name=='int1e_r':return np.array([np.diag(xyz[:,a]) for a in range(3)])
            return np.array([np.diag(xyz[:,a]*xyz[:,b]) for a in range(3) for b in range(3)])
    operators=_ao_integrals(model,DiscreteAO(),state)
    expected=model.conductor.modal_values(xyz)
    np.testing.assert_allclose(operators.integrals[:,0,0],expected[0],atol=1e-13,rtol=1e-13)
    np.testing.assert_allclose(operators.integrals[:,1,1],expected[1],atol=1e-13,rtol=1e-13)
