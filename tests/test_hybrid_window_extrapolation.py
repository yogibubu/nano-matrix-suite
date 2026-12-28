from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csc_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from extrapolate_cascade_windows import residence,lumped_graph


def test_exact_low_domain_and_probability_flow_for_unsorted_levels():
    e=np.array([0.,250.,100.,500.]);W=np.zeros((4,4))
    W[0,1]=2.;W[2,1]=1.;W[0,2]=.5;W[1,3]=3.;W[2,3]=1.
    P=np.array([[0.,0.],[0.,1.],[0.,0.],[1.,0.]])
    tau,terminal=residence(csc_matrix(W),e,P)
    np.testing.assert_allclose(tau[:,0],[0.,.25,.25/.5+.75/3/.5,.25],atol=1e-14)
    np.testing.assert_allclose(terminal.sum(0),1.,atol=1e-14)
    G,ge,label,N=lumped_graph(csc_matrix(W),e,600.,25.)
    initial=np.zeros_like(P);np.add.at(initial,label,P)
    gt,t=residence(G,ge,initial)
    np.testing.assert_allclose(gt[label],tau,atol=1e-14)


def test_high_grain_keeps_low_states_resolved_and_averages_source_rates():
    e=np.array([0.,100.,200.,300.]);W=np.zeros((4,4))
    W[0,1]=1.;W[1,2]=2.;W[1,3]=6.
    G,ge,labels,N=lumped_graph(csc_matrix(W),e,150.,200.)
    assert list(N)==[1,1,2]
    assert G[labels[1],labels[2]]==4.
    P=np.array([0.,0.,1.]);tau,terminal=residence(G,ge,P)
    np.testing.assert_allclose(tau[:,0],[0.,1.,.25])
    np.testing.assert_allclose(terminal[:,0],[1.,0.,0.])


def test_sector_layer_cycles_match_independent_absorbing_solve():
    # Coarse sectors in one grain can exchange population in both directions.
    W=np.array([[0.,1.,2.],[0.,0.,3.],[0.,4.,0.]])
    P=np.array([0.,1.,0.])
    tau,terminal=residence(csc_matrix(W),np.array([0.,110.,120.]),P,np.array([0,1,1]))
    expected=np.linalg.solve(np.diag(W.sum(0)[1:])-W[1:,1:],P[1:])
    np.testing.assert_allclose(tau[1:,0],expected)
    np.testing.assert_allclose(terminal[:,0],[1.,0.,0.])

def test_parity_quotient_respects_hamiltonian_monomials():
    from extrapolate_cascade_windows import harmonic_parity_sectors
    cubic=np.zeros((2,2,2));cubic[0,0,1]=1.
    states=np.array([[0,0],[0,1],[1,0],[1,1],[2,0]])
    labels,metadata=harmonic_parity_sectors(states,{'cubic_cm':cubic})
    assert labels[0]==labels[1]==labels[4]
    assert labels[2]==labels[3]!=labels[0]
    assert metadata['sectors']==2
