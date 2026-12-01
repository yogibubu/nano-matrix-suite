"""Numerical property reconstruction with known source/target mode gauges."""
from itertools import permutations
from types import SimpleNamespace
import numpy as np
import pytest
import matrix_gaussian.numerical_properties as adapter
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM,CM_PER_HARTREE


def setup(monkeypatch,tmp_path,ambiguous=False):
 source=tmp_path/'property.fchk';source.write_text('synthetic axis derivative records')
 modes=np.array([[1.,0.,0.],[0.,1.,0.]])
 mol=SimpleNamespace(harmonic_frequencies_cm=np.array([100.,200.]),masses_amu=np.array([1.]),normal_modes=modes,cartesian_coordinates_bohr=np.zeros((1,3)))
 jac=np.array([[1.,2.,0.],[0.,1.,0.]])
 d2=np.array([[[2.,3.],[3.,4.]],[[1.,-2.],[-2.,5.]]])
 if ambiguous:jac[:]=0.;d2[:]=0.;d2[0,0,1]=d2[0,1,0]=2.
 d3=np.zeros((2,2,2,2))
 for ids,values in [((0,0,0),[1.,2.]),((0,0,1),[2.,3.]),((0,1,1),[3.,4.]),((1,1,1),[4.,5.])]:
  for key in set(permutations(ids)):d3[(slice(None),)+key]=values
 sign=np.array([-1.,1.]);directions=modes.T*sign
 moments=np.stack([(jac@directions).T,np.einsum('aii->ia',d2)])
 num=np.zeros((2,2,3,2))
 for j in range(2):
  num[0,j,:2,:]=d2[:,:,j].T*sign[j]
  num[1,j,:2,:]=d3[:,:,j,j].T
 raw={'NDeriv for static properties':2,'ND12 for static properties':-2,'P':np.array([1.,2.]),'J':jac.T.ravel(),'P num derivs':moments.ravel(),'J num derivs':num.ravel()}
 monkeypatch.setattr(adapter,'_read_fchk_blocks',lambda p:raw)
 monkeypatch.setattr(adapter,'read_gaussian_fchk',lambda p:mol)
 return source,directions,d2,d3


def read(source,**options):
 return adapter.read_gaussian_axis_property(source,property_key='P',jacobian_key='J',component_shape=(2,),cubic_coverage='repeated_index_model',**options)


def test_axis_derivatives_recover_phases_and_taylor_orders(monkeypatch,tmp_path):
 source,directions,d2,d3=setup(monkeypatch,tmp_path)
 got=read(source);sizes=HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE*np.array([100.,200.]))
 np.testing.assert_allclose(got.derivatives[2],d2*sizes[None,:,None]*sizes[None,None,:])
 np.testing.assert_allclose(got.derivatives[3],d3*sizes[None,:,None,None]*sizes[None,None,:,None]*sizes[None,None,None,:])
 np.testing.assert_allclose(got.diagnostics['source_to_target_qmw'],np.diag([-1.,1.]))
 explicit=read(source,numerical_directions_qmw=directions)
 for a,b in zip(got.derivatives,explicit.derivatives):np.testing.assert_allclose(a,b)


def test_ambiguous_gauge_is_not_guessed(monkeypatch,tmp_path):
 source,directions,_,_=setup(monkeypatch,tmp_path,ambiguous=True)
 with pytest.raises(ValueError,match='unresolved'):read(source)
 assert np.all(np.isfinite(read(source,numerical_directions_qmw=directions).derivatives[2]))


def test_unacquired_distinct_derivatives_are_not_claimed_complete(monkeypatch,tmp_path):
 source,_,_,_=setup(monkeypatch,tmp_path)
 with pytest.raises(ValueError,match='repeated_index_model'):
  adapter.read_gaussian_axis_property(source,property_key='P',jacobian_key='J',component_shape=(2,),cubic_coverage='complete')


def test_explicit_symmetrization_preserves_raw_records_and_diagonal(monkeypatch,tmp_path):
 source,_,d2,_=setup(monkeypatch,tmp_path)
 raw=adapter._read_fchk_blocks(source)
 raw['J num derivs'].reshape(2,2,3,2)[0,1,0,0]+=.1
 original=raw['J num derivs'].copy()
 with pytest.raises(ValueError,match='symmetry fails'):read(source)
 got=read(source,symmetrize_second_derivatives=True)
 expected=d2.copy();expected[0,0,1]+=.05;expected[0,1,0]+=.05
 sizes=HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE*np.array([100.,200.]))
 np.testing.assert_allclose(got.derivatives[2],expected*sizes[None,:,None]*sizes[None,None,:])
 np.testing.assert_array_equal(raw['J num derivs'],original)
 assert got.diagnostics['second_derivative_symmetrization_authorized']
 assert not got.diagnostics['second_derivative_symmetry_within_tolerance']
 assert got.diagnostics['independent_diagonal_second_derivative_error_source_units']<1e-12
