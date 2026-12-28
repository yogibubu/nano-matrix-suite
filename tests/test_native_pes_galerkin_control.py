"""Independent small-space checks for the native full-configuration benchmark."""
import importlib.util
from pathlib import Path
import numpy as np

path=Path(__file__).resolve().parents[1]/'docs/reports/h2co_native_vci_20261031/galerkin.py'
spec=importlib.util.spec_from_file_location('native_galerkin_control',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_complete_product_quadrature_matches_independent_padded_oscillator_polynomial():
    cutoff=4;grid=8;w=np.array([1000.,1430.])
    axis=np.polynomial.hermite.hermgauss(grid)[0]
    x,y=np.meshgrid(axis,axis,indexing='ij')
    potential=.5*w[0]*x*x+.5*w[1]*y*y+7*x*y*y+11*x*x*y*y
    model=module.NativeGalerkin(w,cutoff,grid,potential)
    n=cutoff+5;q=np.zeros((n,n))
    for k in range(n-1):q[k,k+1]=q[k+1,k]=np.sqrt((k+1)/2)
    # Powers are formed before projecting to the total-quanta subset.
    full=7*np.kron(q,q@q)+11*np.kron(q@q,q@q)
    indices=np.array([a*n+b for a,b in model.basis])
    reference=full[np.ix_(indices,indices)]+np.diag((model.basis+.5)@w)
    actual=np.column_stack([model.action(v) for v in np.eye(len(model.basis))])
    np.testing.assert_allclose(actual,reference,atol=2e-11,rtol=1e-12)
    np.testing.assert_allclose(model.project(model.lift(np.arange(len(model.basis)))),np.arange(len(model.basis)),atol=1e-12)


def test_direct_nonpolynomial_morse_levels_match_analytic_spectrum():
    w=1200.;a=.06;depth=w/(2*a*a);grid=32
    axis=np.polynomial.hermite.hermgauss(grid)[0]
    potential=depth*np.expm1(-a*axis)**2
    model=module.NativeGalerkin([w],18,grid,potential)
    energies,vectors,residuals=model.solve(4)
    n=np.arange(4)+.5
    expected=w*n-w*w/(4*depth)*n*n
    np.testing.assert_allclose(energies,expected,atol=2e-5,rtol=0)
