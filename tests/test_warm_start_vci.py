"""Validate block refinement against independent dense diagonalization."""
import importlib.util
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]/'docs/reports/h2co_native_vci_20261031'


def load(name):
    spec=importlib.util.spec_from_file_location(name,root/(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def test_warm_start_recovers_full_basis_eigenvalues_and_eigenspace():
    galerkin=load('galerkin');warm=load('warm_start_vci');g=12
    x,y=np.meshgrid(*([np.polynomial.hermite.hermgauss(g)[0]]*2),indexing='ij')
    potential=500*x*x+700*y*y+12*x*y*y+6*x*x*y*y
    old=galerkin.NativeGalerkin([1000.,1400.],3,g,potential)
    _,vectors,_=old.solve(4)
    model=galerkin.NativeGalerkin([1000.,1400.],7,g,potential)
    e,v,r,report=warm.refine(model,old.basis,vectors)
    full=np.column_stack([model.action(a) for a in np.eye(len(model.basis))])
    expected,reference=np.linalg.eigh(full)
    np.testing.assert_allclose(e,expected[:4],atol=1e-8,rtol=0)
    np.testing.assert_allclose(abs(reference[:,:4].T@v),np.eye(4),atol=1e-8,rtol=0)
    assert max(r)<1e-5
    e2,v2,r2,reused=warm.refine(model,model.basis,reference[:,:4])
    np.testing.assert_allclose(e2,expected[:4],atol=1e-8,rtol=0)
    assert reused['iterations']==0 and reused['fine_grid_residual_certificate']
    assert max(r2)<1e-5
