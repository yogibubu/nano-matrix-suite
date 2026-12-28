from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from hot_fermi_proposal import fermi_residues,hot_proxy


def test_cubic_residue_is_independent_of_occupied_spectator():
    H=np.diag([3010.,3000.,4510.,4500.]);H[0,1]=H[1,0]=10.;H[2,3]=H[3,2]=10*np.sqrt(3)
    result=SimpleNamespace(states=((0,1),(2,0),(1,1),(3,0)),frequencies_cm=np.array([1500.,3010.]),
        blocks=(dict(indices=np.arange(4),hamiltonian_cm=H),))
    terms=fermi_residues(result)
    assert len(terms)==1
    np.testing.assert_allclose(terms[0][2],10/np.sqrt(2));assert terms[0][3]==-10


def test_proxy_includes_inverse_hot_fermi_occupation_but_is_not_a_rate():
    w=np.array([1500.,3010.]);X=np.zeros((2,2));D=np.array([[0.,.01]])
    terms=[(1,np.array([2,-1]),10/np.sqrt(2),-10.)]
    n=np.array([[3,0]])
    value=hot_proxy(n,w,X,None,D,w,terms,7510.)
    expected=.01**2/2*(1+1.5)**2*3010**4*1.1
    np.testing.assert_allclose(value,[expected])
