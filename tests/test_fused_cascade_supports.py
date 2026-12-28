from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from benchmark_energy_grained_cascade import fused_moments,integrated
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace
from tests.test_selected_transition_workspace import case
from native_selected_workspace import NativeSelectedTransitionWorkspace
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field


def test_grouped_acquisition_matches_complex_mixed_roots_and_reversed_pairs():
    field,result,prop=case();rng=np.random.default_rng(20261026)
    indices=[1,2,4];U,_=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
    result.blocks=(dict(indices=indices,eigenvectors=U,basis_to_root=[2,0,1],hamiltonian_cm=np.eye(3)),)
    ws=SelectedTransitionWorkspace(result,field,prop)
    for i in range(len(result.states)):
        for j in range(i,len(result.states)):
            z=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3));ws.bare[i,j]=z.real if i==j else z
    pairs=np.array([(i,j) for i in range(len(result.states)) for j in range(len(result.states))])
    expected=ws.moments(pairs);calls=[];original=ws.moments
    def record(pairs):calls.append(len(pairs));return original(pairs)
    ws.moments=record
    actual=fused_moments(ws,pairs)
    np.testing.assert_allclose(actual,expected,rtol=3e-14,atol=3e-14)
    assert calls[0]<len(pairs)


def test_native_migration_preserves_archive_and_resumes_new_orders(tmp_path,monkeypatch):
    field,result,prop=case();modal=_modalize_sonic_field(field)
    first=np.array([[0,1],[0,2],[1,3]])
    extra=np.array([[1,4],[2,4],[3,5]])
    legacy=tmp_path/'legacy.npz';native=tmp_path/'native.npz'
    with SelectedTransitionWorkspace(result,field,prop,cache_path=legacy) as ws:
        expected=ws.moments(first);expected_extra=ws.moments(extra)
    preserved=legacy.read_bytes()
    # Seed a strict subset, so the native path must acquire missing orders.
    other=tmp_path/'subset.npz'
    with SelectedTransitionWorkspace(result,field,prop,cache_path=other) as ws:ws.moments(first)
    with NativeSelectedTransitionWorkspace(result,field,prop,modalized=modal,cache_path=native,
            legacy_cache_path=other,workers=1) as ws:
        assert ws.validation['checked_pairs']>0
        np.testing.assert_allclose(ws.moments(first),expected,rtol=3e-12,atol=3e-12)
        np.testing.assert_allclose(ws.moments(extra),expected_extra,rtol=3e-12,atol=3e-12)
    assert legacy.read_bytes()==preserved
    with NativeSelectedTransitionWorkspace(result,field,prop,modalized=modal,cache_path=native,workers=1) as ws:
        def forbidden(*args):raise AssertionError('completed native orders reacquired')
        monkeypatch.setattr('native_selected_workspace.native_task',forbidden)
        np.testing.assert_allclose(ws.moments(extra),expected_extra,rtol=3e-12,atol=3e-12)


def test_sparse_downward_solver_removes_only_exact_zero_channels():
    e=np.array([0.,100.,200.]);up=np.array([1,2,2]);lo=np.array([0,0,1]);rates=np.array([2.,0.,2.]);initial=np.array([0.,0.,1.])
    residence,report=integrated(e,up,lo,rates,initial)
    np.testing.assert_allclose(residence,[0.,.5,.5],atol=1e-14)
    # Equal-rate sequential two-photon decay: <E>/E0=(1+k*t/2)exp(-k*t).
    t=report['cooling_time_90_s']
    assert abs((1+t)*np.exp(-2*t)-.1)<1e-8
    r2,report2=integrated(e,up[[0,2]],lo[[0,2]],rates[[0,2]],initial)
    np.testing.assert_array_equal(r2,residence)
    assert abs(report2['cooling_time_90_s']-t)<1e-12


def test_energy_ordered_triangular_cooling_matches_independent_dense_exponential():
    from scipy.linalg import expm
    from scipy.optimize import brentq
    # Deliberately unsorted states and branching through two distinct levels.
    e=np.array([0.,250.,100.,500.]);up=np.array([3,3,3,1,1,2]);lo=np.array([0,1,2,0,2,0])
    rates=np.array([.2,3.,.8,2.,.7,.4]);initial=np.array([0.,0.,0.,1.])
    G=np.zeros((4,4))
    for a,b,k in zip(up,lo,rates):G[b,a]+=k;G[a,a]-=k
    exact=brentq(lambda t:e@expm(G*t)@initial-50.,0.,100.,xtol=1e-13)
    residence,report=integrated(e,up,lo,rates,initial)
    assert abs(report['cooling_time_90_s']-exact)<2e-8
    assert report['ode_probability_error']<1e-12
