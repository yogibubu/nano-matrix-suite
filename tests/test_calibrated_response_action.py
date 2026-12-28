"""Execution choices preserve the reference and remain fixed after qualification."""
import numpy as np
import pytest
from matrix_numerics.native import CalibratedAction


@pytest.mark.parametrize('candidate_seconds,corrupt,expected',[(.2,False,'candidate'),(2.,False,'reference'),(.2,True,'reference')])
def test_selects_only_an_agreeing_faster_action_and_does_not_retime(candidate_seconds,corrupt,expected):
    calls=[];a=np.array([[2.,.3],[.3,1.]])
    def reference(x):calls.append('reference');return x@a
    def candidate(x):calls.append('candidate');return x@a+(.01 if corrupt else 0)
    stamps=iter((0.,1.,1.,1.+candidate_seconds,1.+candidate_seconds,2.+candidate_seconds))
    action=CalibratedAction(reference,candidate,clock=lambda:next(stamps))
    x=np.array([[1.,2.],[3.,4.]])
    np.testing.assert_array_equal(action(x),reference(x))
    assert action.selected==expected
    before=len(calls);np.testing.assert_array_equal(action(2*x),2*x@a)
    assert calls[before:]==[expected]


def test_a_changing_reference_cannot_qualify_any_backend():
    calls=[];stamps=iter(range(6))
    def reference(x):calls.append(1);return x+len(calls)
    action=CalibratedAction(reference,lambda x:x,clock=lambda:next(stamps))
    with pytest.raises(RuntimeError,match='reference action changed'):action(np.ones((2,2)))


@pytest.mark.parametrize('choose_candidate',[False,True])
def test_auto_grid_choice_reuses_qualified_profile_and_tracks_reference_changes(monkeypatch,tmp_path,choose_candidate):
    pytest.importorskip('pyscf')
    from pyscf import gto,dft,lib
    from scipy.linalg import eigh
    from matrix_pyscf.tda_operator import restricted_tda_operator
    from matrix_pyscf.damped_response import PySCFIterativePolarizability
    from matrix_pyscf import mo_xc
    lib.num_threads(1)
    mol=gto.M(atom='H 0 0 0; H 0 0 .74',basis='sto-3g',verbose=0)
    mf=dft.RKS(mol).density_fit();mf.xc='CAM-B3LYP';mf.grids.level=0
    _,mf.mo_coeff=eigh(mf.get_hcore(),mf.get_ovlp())
    mf.mo_occ=np.array([2.,0.]);mf.mo_energy=np.array([-.5,.3]);mf.converged=True
    native=restricted_tda_operator(mf)[0]
    monkeypatch.setenv('MATRIX_PYSCF_GRID_BACKEND','auto')
    monkeypatch.setenv('MATRIX_PYSCF_AO_DF_CHECKPOINT','1')
    initial=CalibratedAction.__init__
    def controlled(self,*args,**kwargs):
        duration=.2 if choose_candidate else 2.
        stamps=iter((0.,1.,1.,1.+duration,1.+duration,2.+duration));kwargs['clock']=lambda:next(stamps)
        initial(self,*args,**kwargs)
    monkeypatch.setattr(CalibratedAction,'__init__',controlled)
    optimized=restricted_tda_operator(mf,df_exchange_cache=tmp_path)[0]
    x=np.array([.7+.3j]);np.testing.assert_allclose(optimized(x),native(x),rtol=3e-12,atol=3e-12)
    expected='candidate' if choose_candidate else 'reference'
    assert optimized.contraction_metadata()['grid_backend_selection']['selected']==expected
    def forbidden(*args,**kwargs):raise AssertionError('Do not recalibrate or build the rejected cache')
    monkeypatch.setattr(CalibratedAction,'__init__',forbidden)
    if not choose_candidate:monkeypatch.setattr(mo_xc.GGAOrbitalGridResponse,'__init__',forbidden)
    provider=PySCFIterativePolarizability(mf,df_exchange_cache=tmp_path,tolerance=1e-9)
    record=provider.record(laser_nm=514.5,damping_hartree=.0037)
    status=record['metadata']['grid_backend_selection']
    assert status['selected']==expected and status['reused_calibration']
    mf.mo_energy=mf.mo_energy.copy();mf.mo_energy[1]+=.01
    with pytest.raises(AssertionError,match='Do not recalibrate'):
        restricted_tda_operator(mf,df_exchange_cache=tmp_path)
