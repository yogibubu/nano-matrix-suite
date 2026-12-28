"""Independent padded-oscillator check of vectorized VCI dipoles."""
import importlib.util
from itertools import product
from math import factorial
from pathlib import Path
import numpy as np


def test_polynomial_projection_matches_padded_kronecker_operators():
    root=Path(__file__).resolve().parents[1]/'docs/reports/h2co_native_vci_20261031'
    spec=importlib.util.spec_from_file_location('vci_dipole',root/'vci_dipole.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    cutoff=5;padded=9
    basis=np.array([(i,j) for i in range(cutoff+1) for j in range(cutoff+1-i)])
    rng=np.random.default_rng(4911);vectors=np.linalg.qr(rng.normal(size=(len(basis),6)))[0]
    tensors=[rng.normal(size=(3,)+(2,)*degree) for degree in (1,2,3)]
    actual=m.project_polynomial(basis,vectors,tensors)
    q=np.diag(np.sqrt(np.arange(1,padded)/2),1);q+=q.T
    operators=[np.kron(q,np.eye(padded)),np.kron(np.eye(padded),q)]
    indices=basis[:,0]*padded+basis[:,1]
    for c in range(3):
        reference=np.zeros((padded**2,)*2)
        for degree,tensor in enumerate(tensors,1):
            for row in product(range(2),repeat=degree):
                term=np.eye(padded**2)
                for i in row:term=term@operators[i]
                reference+=tensor[(c,)+row]/factorial(degree)*term
        expected=vectors.T@reference[np.ix_(indices,indices)]@vectors
        np.testing.assert_allclose(actual[c],expected,atol=1e-12,rtol=1e-12)
