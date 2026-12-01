"""Roundoff in an already modal reference must preserve signed intensities."""
from itertools import permutations
import numpy as np
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field,solve_sonic_gvpt2
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,SonicMomentumPropertyDerivatives,sonic_gvpt2_spectrum
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def fields():
    w=np.array([1300.,1620.,3070.]);cm=219474.6313705;metric=HESSIAN_EIGENVALUE_TO_CM**2/cm;n=3;np.random.default_rng(271)
    f3=np.zeros((n,)*3);f4=np.zeros((n,)*4)
    for i in range(n):
        f3[i,i,i]=-170.;f4[i,i,i,i]=110.
    for index in [(0,0,2),(1,1,2),(0,1,2)]:
        for ix in set(permutations(index)):f3[ix]=30.
    f2=np.diag(w/cm);g0=np.diag(w/metric)
    off=np.array([[0.,-1.,1.],[-1.,0.,-1.],[1.,-1.,0.]])
    return [SonicVPT2Input(f2+scale*off/cm,f3/cm,f4/cm,g0+scale*off/metric,np.zeros((n,)*3),np.zeros((n,)*4),0.) for scale in [0.,1e-11,-1e-11]]


def test_modal_displacements_keep_the_frozen_reference_phase():
    cm=219474.6313705;metric=HESSIAN_EIGENVALUE_TO_CM**2/cm
    for f in fields():
        w,m,*_=_modalize_sonic_field(f)
        np.testing.assert_allclose(m/np.sqrt(w/metric)[None,:],np.eye(3),atol=1e-10)


def test_roundoff_preserves_infrared_and_signed_vcd():
    rng=np.random.default_rng(32);e=SonicPropertyDerivatives(rng.normal(size=(3,3))*.04,rng.normal(size=(3,3,3))*.002,np.zeros((3,3,3,3)));e=SonicPropertyDerivatives(e.first,(e.second+e.second.swapaxes(1,2))/2,e.third)
    m=SonicMomentumPropertyDerivatives(rng.normal(size=(3,3))*1e-5,np.zeros((3,3,3)),np.zeros((3,3,3,3)))
    spectra=[]
    for f in fields():
        r=solve_sonic_gvpt2(f,max_quanta=2,max_states=50,resonance_policy='gdv')
        spectra.append(sonic_gvpt2_spectrum(r,field=f,dipole=e,magnetic_dipole=m))
    for s in spectra[1:]:
        np.testing.assert_allclose(s.transition_energies_cm,spectra[0].transition_energies_cm,atol=1e-7)
        np.testing.assert_allclose(s.ir_intensities_km_mol,spectra[0].ir_intensities_km_mol,atol=1e-9)
        np.testing.assert_allclose(s.vcd_rotatory_strength_au,spectra[0].vcd_rotatory_strength_au,atol=1e-14)
