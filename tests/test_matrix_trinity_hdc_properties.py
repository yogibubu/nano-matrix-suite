"""Generic HDC derivatives, tensor amplitudes and unprojected monomial action."""
from types import SimpleNamespace
from itertools import product
import numpy as np
import pytest
from matrix_trinity import HDCPropertyExpansion,hdc_property_matrix,hdc_property_spectrum,hdc_property_bilinear


def model(basis,identity='Q',seed=None):
 basis=np.array(basis,int);n=len(basis)
 u=np.eye(n,dtype=complex)
 if seed is not None:
  rng=np.random.default_rng(seed);u=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))[0]
 return SimpleNamespace(basis=basis,frequencies_cm=np.ones(basis.shape[1])*100.,basis_id=identity,eigenvectors=u,energies_cm=np.arange(n)*100.)


def test_cubic_property_uses_complete_products_before_projection():
 result=model([[0],[1],[2],[3]])
 expansion=HDCPropertyExpansion((2.,np.array([3.]),np.array([[8.]]),np.array([[[6.]]])),1,'Q','au')
 got=hdc_property_matrix(result,expansion)['matrix']
 q=(np.diag(np.sqrt(np.arange(1,8)),1)+np.diag(np.sqrt(np.arange(1,8)),-1))/np.sqrt(2)
 expected=2*np.eye(8)+3*q+4*q@q+q@q@q
 np.testing.assert_allclose(got,expected[:4,:4],atol=1e-12)
 # Projecting Q first loses upper-boundary contributions to Q^2 and Q^3.
 assert not np.allclose(got,2*np.eye(4)+3*q[:4,:4]+4*q[:4,:4]@q[:4,:4]+np.linalg.matrix_power(q[:4,:4],3))


def test_mixed_taylor_factorials_are_not_counted_twice():
 states=list(product(range(2),repeat=2));result=model(states)
 expansion=HDCPropertyExpansion((0.,np.zeros(2),np.array([[2.,5.],[5.,6.]])),2,'Q','au')
 got=hdc_property_matrix(result,expansion)['matrix']
 assert got[0,3]==pytest.approx(2.5)
 np.testing.assert_allclose(got.diagonal(),[2.,5.,3.,6.])


def test_cross_surface_uses_generated_outside_initial_support():
 initial=model([[0]],'initial');final=model([[0]],'final');seen=[]
 def overlap(final_states,source_states):
  seen.extend(source_states[:,0].tolist())
  return np.array([[.8 if s[0]==0 else .4 for s in source_states]])
 expansion=HDCPropertyExpansion((0.,np.array([1.])),1,'initial','au')
 result=hdc_property_matrix(initial,expansion,final=final,overlap=overlap)
 assert result['matrix'][0,0]==pytest.approx(.4/np.sqrt(2))
 assert 1 in seen
 with pytest.raises(ValueError,match='overlap callback'):
  hdc_property_matrix(initial,expansion,final=final)


def test_tensor_two_surface_rotation_and_absolute_populations():
 initial=model([[0],[1],[2]],'i',2);final=model([[0],[1]],'f',3)
 tensor=np.array([[1.,2j],[3.,4.]])
 expansion=HDCPropertyExpansion((tensor,),1,'i','tensor_au')
 overlap_matrix=np.array([[.8,.2,.1],[.3,.7,.2]])
 def overlap(final_states,source_states):return overlap_matrix[:,source_states[:,0]]
 r=hdc_property_spectrum(initial,expansion,final=final,overlap=overlap,initial_levels=[0,1],initial_populations=[.5,.25])
 expected=final.eigenvectors.conj().T@overlap_matrix@initial.eigenvectors[:,:2]
 expected=np.array([expected[f,i]*tensor for i in range(2) for f in range(2)])
 np.testing.assert_allclose(r['amplitudes'],expected,atol=1e-12)
 np.testing.assert_allclose(r['strengths'],hdc_property_bilinear(expected).real,atol=1e-12)
 np.testing.assert_allclose(r['populations'],[.5,.5,.25,.25])


def test_signed_complex_interference_and_coherent_polarization():
 a=np.array([[1.,2j],[3.,4.]])
 b=np.array([[2j,1.],[1j,-2.]])
 np.testing.assert_allclose(hdc_property_bilinear(a,b),np.sum(a.conj()*b,axis=1))
 polarization=np.array([1.,1j]);metric=np.outer(polarization.conj(),polarization)
 np.testing.assert_allclose(hdc_property_bilinear(a,contraction=metric),abs(a@polarization)**2)
 assert np.any(hdc_property_bilinear(a,b).imag!=0)


def test_derivative_and_coordinate_gates():
 with pytest.raises(ValueError,match='symmetric'):
  HDCPropertyExpansion((0.,np.zeros(2),np.array([[1.,2.],[0.,1.]])),2,'Q','au')
 with pytest.raises(ValueError,match='finite derivatives'):
  HDCPropertyExpansion((0.,np.zeros((2,2))),2,'Q','au')
 with pytest.raises(ValueError,match='coordinate_id'):
  hdc_property_matrix(model([[0]]),HDCPropertyExpansion((0.,),1,'wrong','au'))
 with pytest.raises(MemoryError,match='working-set'):
  hdc_property_matrix(model([[0],[1]]),HDCPropertyExpansion((0.,),1,'Q','au'),maximum_dense_bytes=1)
 with pytest.raises(MemoryError,match='monomial'):
  list(HDCPropertyExpansion((0.,np.zeros(2),np.zeros((2,2))),2,'Q','au').terms(maximum_terms=1))


def test_native_duschinsky_callback_covers_electrical_generated_states():
 from matrix_trinity import HarmonicVibronicModel,hdc_harmonic_overlap
 harmonic=HarmonicVibronicModel([100.],[100.],[[1.]],[1.],0.,[1.,0.,0.],np.zeros((3,1)))
 callback=hdc_harmonic_overlap(harmonic,maximum_quanta=3,maximum_integrals=1000)
 initial=model([[0]],'initial');final=model([[0]],'final')
 property=HDCPropertyExpansion((0.,np.ones(1)),1,'initial','au')
 result=hdc_property_matrix(initial,property,final=final,overlap=callback)
 np.testing.assert_allclose(result['matrix'],[[-.5*np.exp(-.25)]],atol=1e-12)
