"""Numerical inverse-GIC derivatives and twelve-dimensional PAS acquisition."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from qualify_pas_hch4 import Provider,native_metric_jet,actual_acquisition,MASSES
from qualify_public_pes import hessian,gradient
from reduced_molecular_models import metric_jet
from matrix_smith import write_reaction_path_build_sections_from_cartesian
from scipy.linalg import null_space
from h_ch4_internal_path import rigid_basis


@pytest.fixture(scope='module')
def provider(tmp_path_factory):
    x=np.array([[0.,0.,1.390349911557],[0.,0.,0.],
        [1.043429531199,0.,-.315606519998],[-.521714765600,.903636481077,-.315606519998],
        [-.521714765600,-.903636481077,-.315606519998],[0.,0.,2.263128584058]])
    directory=tmp_path_factory.mktemp('hch4_jet');source=directory/'saddle.xyz'
    source.write_text('6\nC3v channel\n'+'\n'.join(a+' '+' '.join(map(str,row)) for a,row in zip(['H','C','H','H','H','H'],x))+'\n')
    definition=write_reaction_path_build_sections_from_cartesian(source,directory/'saddle.xyzin',symmetry_group='C3v')
    def pes(x):
        return sum((np.linalg.norm(x[i]-x[j])-(1.+.03*(i+j)))**2 for i in range(6) for j in range(i))
    frame=null_space(rigid_basis(x,MASSES).T)
    return Provider(pes,x,np.linspace(500.,3000.,12),frame,'internal',definition)


def test_inverse_gic_gradient_and_nonstationary_hessian_match_energy_differences(provider):
    z=np.zeros(12);z[[0,5,8]]=[.01,-.02,.015];active=[0,5,8]
    axes=np.eye(12)[:,active]
    fun=lambda q:provider.raw_energy(z+axes@q)
    numerical_g=gradient(fun,np.zeros(3),h=2e-4)
    numerical_h=(4*hessian(fun,np.zeros(3),.002)-hessian(fun,np.zeros(3),.004))/3
    np.testing.assert_allclose(provider.gradient(z)[active],numerical_g,rtol=3e-7,atol=2e-5)
    np.testing.assert_allclose(provider.hessian(z)[np.ix_(active,active)],numerical_h,rtol=3e-6,atol=3e-4)
    numeric_J=np.column_stack([(provider.geometry(z+e)-provider.geometry(z-e)).ravel()/(4e-5) for e in axes.T*2e-5])
    np.testing.assert_allclose(provider.jacobian(z)[:,active],numeric_J,rtol=2e-7,atol=2e-8)


def test_analytic_constraint_metric_matches_direct_embedding_metric(provider):
    active=[0,5,8];axes=np.eye(12)[:,active]
    exact=native_metric_jet(provider,active,step=.02)
    numerical=metric_jet(lambda z:provider.geometry(axes@z),MASSES,3,step=.02)
    for a,b in zip(exact,numerical):np.testing.assert_allclose(a,b,rtol=2e-5,atol=3e-6)


def test_twelve_mode_auxiliary_acquisition_does_not_use_hessian_axes_for_auxiliaries():
    n=12;C=np.zeros((n,)*3);Q=np.zeros((n,)*4)
    from itertools import permutations
    for array,key,value in [(C,(2,2,7),3.),(Q,(2,2,7,7),5.),(Q,(2,2,2,7),7.)]:
        for index in set(permutations(key)):array[index]=value
    class Polynomial:
        def __init__(self):self.n=n;self.packet_calls=Counter();self.cache={}
        def energy(self,z):
            return np.dot(z,z)/2+np.einsum('ijk,i,j,k',C,z,z,z)/6+np.einsum('ijkl,i,j,k,l',Q,z,z,z,z)/24
        def gradient(self,z):return z+np.einsum('ijk,j,k->i',C,z,z)/2+np.einsum('ijkl,j,k,l->i',Q,z,z,z)/6
        def hessian(self,z):return np.eye(n)+np.einsum('ijk,k->ij',C,z)+np.einsum('ijkl,k,l->ij',Q,z,z)/2
        def acquire(self,z,h,primary):
            assert not tuple(primary)
            from matrix_gf import acquire_tiered_anharmonic
            return acquire_tiered_anharmonic(self.energy,self.gradient,self.hessian,z,reaction_mode=0,steps=h)
    result=actual_acquisition(Polynomial(),[],[2,7])
    assert result['cubic'][2,2,7]==pytest.approx(3.,abs=1e-10)
    assert result['quartic'][2,2,7,7]==pytest.approx(5.,abs=1e-10)
    assert result['quartic'][2,2,2,7]==pytest.approx(7.,abs=1e-10)
    assert np.isnan(result['cubic'][1,3,5])
