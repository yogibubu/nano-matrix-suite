from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from benchmark_local_cascade_rates import continued_result,DressedBare


@dataclass
class Result:
    states:tuple
    energies_cm:np.ndarray
    deperturbed_cm:np.ndarray
    blocks:tuple


def test_root_transport_and_hermitian_block_reprojection():
    states=((1,0),(0,2));H=np.array([[99.,3.],[3.,158.]])
    ev,U=np.linalg.eigh(H);b=dict(indices=np.array([0,1]),hamiltonian_cm=H,eigenvalues_cm=ev,eigenvectors=U,basis_to_root=np.array([0,1]))
    original=Result(states,ev,H.diagonal().copy(),(b,))
    L=np.array([100.,80.]);X=np.diag([-1.,-.5]);ref=np.array([90.,70.])
    same,changed,_=continued_result(original,L,X,(ref,0.,np.array([3.,3.]),np.ones(2)))
    assert not changed
    np.testing.assert_array_equal(same.energies_cm,original.energies_cm)
    new,changed,overlap=continued_result(original,L,X,(ref,0.,np.array([.5,1.]),np.ones(2)))
    assert changed=={0,1} and overlap>.9
    np.testing.assert_allclose(new.blocks[0]['hamiltonian_cm'],new.blocks[0]['hamiltonian_cm'].conj().T)
    np.testing.assert_array_equal(original.blocks[0]['hamiltonian_cm'],H)


def test_bare_cache_is_not_modified_by_dressing():
    raw=np.ones((3,2),complex);cache={(0,1):raw.copy()}
    continuation=(np.array([90.]),0.,np.array([1.]),np.array([2.]))
    dressed=DressedBare(cache,np.array([[10],[11]]),continuation)[0,1]
    np.testing.assert_array_equal(cache[0,1],raw)
    np.testing.assert_array_equal(dressed[0],raw[0])
    assert np.all(abs(dressed[1:])<abs(raw[1:]))
