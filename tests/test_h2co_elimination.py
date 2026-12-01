"""WHB2017 source qualification and regular internal molecular coordinates."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from formaldehyde_elimination import FormaldehydeSurface,reference_examples,finite_jet,MASSES
from h_ch4_internal_path import FormaldehydeValenceChart,rigid_basis
from scipy.linalg import null_space

X=np.array([[0.,0.,0.],[1.17442,0.,0.],[-.58795,1.52357,0.],[-1.03290,.32335,0.]])


def test_archived_source_reference_energies():
    assert max(reference_examples(FormaldehydeSurface()))<1e-10


def test_h2co_chart_roundtrip_and_horizontal_rank():
    chart=FormaldehydeValenceChart.from_geometry(X)
    np.testing.assert_allclose(chart.reconstruct(chart.q),X,atol=1e-14)
    frame=null_space(rigid_basis(X,MASSES).T)
    j=np.repeat(np.sqrt(MASSES),3)[:,None]*chart.jacobian()
    assert np.linalg.matrix_rank(frame.T@j)==6
    q=chart.q.copy();q[1]+=.2;q[3]+=.1;y=chart.reconstruct(q)
    assert np.linalg.norm(y[2]-y[0])==pytest.approx(chart.q[1]+.2)
    assert np.linalg.norm(y[3]-y[2])==pytest.approx(chart.q[3]+.1)


def test_finite_jet_keeps_mixed_derivatives_and_cubic_sign():
    def potential(q):
        x,y=q;return 42+2*x+3*y-x*x+2*y*y+5*x*x*y+7*x*y*y+11*x*x*y*y+13*x**4
    tensors,_=finite_jet(potential,2,.07)
    np.testing.assert_allclose(tensors[0],[2.,3.],atol=1e-10)
    np.testing.assert_allclose(tensors[1],np.diag([-2.,4.]),atol=1e-9)
    assert tensors[2][0,0,1]==pytest.approx(10.,abs=1e-8)
    assert tensors[2][0,1,1]==pytest.approx(14.,abs=1e-8)
    assert tensors[3][0,0,1,1]==pytest.approx(44.,abs=1e-7)
    assert tensors[3][0,0,0,0]==pytest.approx(312.,abs=1e-7)


def test_chart_rigid_transform_reconstructs_same_geometry():
    rng=np.random.default_rng(381);rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
    y=X@rotation+[.3,-.2,.7];chart=FormaldehydeValenceChart.from_geometry(y)
    np.testing.assert_allclose(chart.reconstruct(chart.q),y,atol=1e-14)
    np.testing.assert_allclose(chart.q[:5],FormaldehydeValenceChart.from_geometry(X).q[:5],atol=1e-14)
