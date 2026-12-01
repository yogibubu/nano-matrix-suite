"""Numerical optical kernel derivatives and TDA/full-TD contracts."""
from dataclasses import replace
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from matrix_apoc import ElectronicState,ApocSolvationIntegrals,apoc_solvation_source,solvation_fock_ao
from matrix_epoc import CPCMConfinement,NonequilibriumCPCM
from matrix_epoc.solvent_td_protocol import fast_electronic_response,attach_optical_response,run_ellipsoidal_td_protocol


@pytest.fixture(params=[(8.,8.,8.),(10.,8.,6.)])
def case(request):
    xyz=np.array([[0,0,-.7],[0,0,.7]])
    state=ElectronicState(np.array([1,1]),xyz,np.eye(2),(np.eye(2),),(np.array([2.,0.]),))
    m=NonequilibriumCPCM.compile(CPCMConfinement(np.zeros(3),np.array(request.param),np.eye(3),maximum_degree=2),
                                 static_dielectric=78.4,optical_dielectric=1.8)
    rng=np.random.default_rng(19)
    op=rng.normal(size=(len(m.conductor.modes),2,2))*.1
    op=(op+op.swapaxes(1,2))/2
    operators=ApocSolvationIntegrals.bind(m,state,op,provenance='synthetic AO response oracle')
    return m,state,operators


@pytest.mark.parametrize('symmetric',[True,False])
def test_fast_kernel_matches_fock_finite_difference(case,symmetric,record_property):
    m,state,operators=case
    a=apoc_solvation_source(m,state,operators)
    slow=m.freeze(a)
    direction=np.array([[.2,.7],[-.3,-.2]])
    if symmetric:direction=(direction+direction.T)/2
    delta_m=-np.einsum('ij,mji->m',direction,operators.integrals)
    eps=2e-5
    def shifted(sign):
        return m.source(np.array(a.moments)+sign*eps*delta_m,state_id='S0',source_id='fd',geometry_id=a.geometry_id)
    numerical=(solvation_fock_ao(m,shifted(1),slow,operators)-solvation_fock_ao(m,shifted(-1),slow,operators))/(2*eps)
    actual=fast_electronic_response(m,operators,direction)
    error=float(np.max(np.abs(actual-numerical)))
    record_property('optical_kernel_fd_max_error',error)
    assert_allclose(actual,numerical,atol=2e-11,rtol=1e-8)
    assert np.einsum('ij,ji->',direction,actual) <= 1e-14


def test_kernel_batch_reciprocity_and_dielectric_limits(case):
    m,_,op=case
    rng=np.random.default_rng(22)
    a=rng.normal(size=(2,2));b=rng.normal(size=(2,2))
    batch=fast_electronic_response(m,op,np.array([a,b]))
    assert_allclose(batch[0],fast_electronic_response(m,op,a))
    assert_allclose(np.einsum('ij,ji->',a,batch[1]),np.einsum('ij,ji->',b,batch[0]),atol=1e-14)
    vacuum=replace(m,static_dielectric=1.,optical_dielectric=1.)
    assert_allclose(fast_electronic_response(vacuum,op,a),0.,atol=0)
    no_fast=replace(m,optical_dielectric=1.)
    assert_allclose(fast_electronic_response(no_fast,op,a),0.,atol=0)
    other_static=replace(m,static_dielectric=20.)
    assert_allclose(fast_electronic_response(other_static,op,a),batch[0],atol=0)


@pytest.mark.parametrize('singlet',[True,False])
def test_attachment_preserves_original_kernel_and_triplet_policy(case,singlet):
    m,_,op=case
    class Response:
        def gen_response(self,**kwargs):return lambda dm:3*np.asarray(dm)
    td=attach_optical_response(Response(),m,op)
    dm=np.array([[.2,.3],[.4,-.2]])
    expected=3*dm+(fast_electronic_response(m,op,dm) if singlet else 0)
    assert_allclose(td.gen_response(singlet=singlet)(dm),expected)


@pytest.mark.parametrize('bad',[np.zeros((3,3)),np.full((2,2),np.nan),np.eye(2)*1j])
def test_invalid_density_response(case,bad):
    with pytest.raises(ValueError):fast_electronic_response(case[0],case[2],bad)


def test_mismatched_cavity(case):
    m,_,op=case
    other=NonequilibriumCPCM.compile(replace(m.conductor.confinement,center_bohr=np.array([.1,0,0])),
        static_dielectric=78.4,optical_dielectric=1.8)
    with pytest.raises(ValueError):fast_electronic_response(other,op,np.eye(2))


@pytest.mark.parametrize('response',['TDA-DFT','TD-DFT'])
def test_both_routes_resolve_exactly(response):
    from matrix_core import load_keymaker_protocol_library
    p=load_keymaker_protocol_library().resolve_action('prediction_assignment','epoc.solvent_td',options={'response_model':response})
    assert p.protocol_id=='epoc-ellipsoidal-solvent-td-dft.v1'
    assert p.owner_api=='matrix_epoc.solvent_td_protocol'


def request(tmp_path):
    return dict(schema='matrix.epoc.solvent_td_request.v1',backend='pyscf',response_model='TDA-DFT',
        basis='6-31g',xc='b3lyp',nstates=3,molecule=dict(atoms=[['H',[0,0,-.37]],['H',[0,0,.37]]],unit='angstrom',charge=0,spin=0),
        cavity=dict(center_bohr=[0,0,0],semiaxes_bohr=[8,8,8],rotation=np.eye(3).tolist()),
        dielectrics=dict(static=78.4,optical=1.8),output_directory=str(tmp_path/'output'))


@pytest.mark.parametrize('response',['TDA-DFT','TD-DFT'])
def test_missing_authorization_does_not_launch(tmp_path,monkeypatch,response):
    from matrix_core import CALCULATION_AUTHORIZATION_BUNDLE_ENV
    monkeypatch.delenv(CALCULATION_AUTHORIZATION_BUNDLE_ENV,raising=False)
    r=request(tmp_path);r['response_model']=response
    p=tmp_path/'request.json';p.write_text(json.dumps(r))
    with pytest.raises(RuntimeError,match='authorization'):run_ellipsoidal_td_protocol(p)
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('key,value',[('response_model','CIS'),('nstates',0),('nstates',True),('nstates',7),('xc',''),('basis','')])
def test_bad_request_rejected_before_launch(tmp_path,key,value):
    r=request(tmp_path);r[key]=value
    p=tmp_path/'request.json';p.write_text(json.dumps(r))
    with pytest.raises(ValueError):run_ellipsoidal_td_protocol(p)
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('response',['TDA-DFT','TD-DFT'])
def test_approved_cli_uses_exact_response_model(tmp_path,monkeypatch,capsys,response):
    from matrix_gui import keymaker_cli
    import matrix_epoc.solvent_td_protocol as owner
    r=request(tmp_path);r['response_model']=response
    path=tmp_path/'request.json';path.write_text(json.dumps(r))
    called=[]
    monkeypatch.setattr(owner,'run_ellipsoidal_td_protocol',lambda p: called.append(p) or {'accepted':True,'response_model':response})
    assert keymaker_cli.run(['--epoc-solvent-td',str(path)])==0
    assert called==[path]
    assert json.loads(capsys.readouterr().out)['response_model']==response
