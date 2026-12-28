"""Independent padded Cartesian-oscillator check of the J=0 kinetic term."""
import importlib.util,sys
from pathlib import Path
import numpy as np


def test_factorized_metric_matches_unprojected_angular_momentum_square():
    root=Path(__file__).resolve().parents[1]/'docs/reports/h2co_native_vci_20261031'
    sys.path.insert(0,str(root))
    spec=importlib.util.spec_from_file_location('eckart_vci',root/'eckart_vci.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    basis=m.shell_basis(2,4);c=np.zeros((2,1,2));c[0,0,1]=1.3;c[1,0,0]=-.7
    factors=m.angular_factors(basis,c)
    actual=sum((.5*(a.T@a).toarray() for a in factors),np.zeros((len(basis),)*2))
    n=10;raising=np.diag(np.sqrt(np.arange(1,n)/2),-1)
    q=raising+raising.T;p=1j*(raising-raising.T)
    angular=1.3*np.kron(p,q)-.7*np.kron(q,p)
    full=.5*angular@angular;indices=basis[:,0]*n+basis[:,1]
    np.testing.assert_allclose(actual,full[np.ix_(indices,indices)],atol=1e-12)
    assert np.linalg.eigvalsh(actual).min()>-1e-12
