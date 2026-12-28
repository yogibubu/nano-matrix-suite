"""Passive finite-cluster contribution: analytic single-site and solver controls."""
from copy import deepcopy
import numpy as np
import pytest
from matrix_trinity.omega_fqfmu import HARTREE_NM,interband_polarizability,omega_fqfmu_fields,published_material
from matrix_trinity.omega_quadrupoles import omega_fqfmu_quadrupole_response

@pytest.mark.parametrize('metal',['Ag','Au'])
@pytest.mark.parametrize('quadrupoles',[False,True])
def test_single_site_lorentz_response_is_the_analytic_causal_susceptibility(metal,quadrupoles):
    m=published_material(metal);m['finite_cluster_lorentz']=dict(energy_hartree=.1,strength=.025,linewidth_hartree=.0074)
    wave=np.array([450.,514.5]);w=HARTREE_NM/wave;epsilon=(.2+1.5j)**2
    expected=(epsilon-1+m['plasma_frequency']**2/(w*(w+1j/m['tau'])))/(4*np.pi*m['atom_density'])
    expected+=.025/(.1**2-w*w-1j*.0074*w)
    options=dict(atoms_bohr=[[0.,0.,0.]],probe_bohr=[0.,0.,10.],material=m,optical_constants=[[400.,.2,1.5],[550.,.2,1.5]],polarization=[0.,0.,1.],solver='direct',return_response=True)
    if quadrupoles:
        q=omega_fqfmu_quadrupole_response(wave,quadrupole_polarizability=.2+.1j,quadrupole_static=.2,**options)
    else:q=omega_fqfmu_fields(wave,**options)
    np.testing.assert_allclose(q.total_dipole[:,2],expected,atol=2e-12,rtol=2e-13)
    np.testing.assert_allclose(q.total_dipole[:,:2],0.,atol=2e-13)

@pytest.mark.parametrize('mode',[{'energy_hartree':float('nan'),'strength':.1,'linewidth_hartree':.01},{'energy_hartree':.1,'strength':-1.,'linewidth_hartree':.01},{'energy_hartree':.1,'strength':.1,'linewidth_hartree':0.},{'energy_hartree':.1}])
def test_invalid_or_active_mode_is_rejected(mode):
    m=published_material('Ag');m['finite_cluster_lorentz']=mode
    with pytest.raises(ValueError):interband_polarizability(.09,1.+1j,m)

def test_mode_has_nonnegative_absorption_and_conjugate_frequency_symmetry():
    m=published_material('Ag');m['finite_cluster_lorentz']=dict(energy_hartree=.1,strength=.025,linewidth_hartree=.0074)
    w=np.linspace(.01,.3,301);base=deepcopy(m);base.pop('finite_cluster_lorentz')
    drude=1-m['plasma_frequency']**2/(w*(w+1j/m['tau']))
    epsilon=drude+4*np.pi*m['atom_density']*(2+1j)
    addition=interband_polarizability(w,epsilon,m)-interband_polarizability(w,epsilon,base)
    assert np.min(addition.imag)>0
    negative=interband_polarizability(-w,epsilon.conj(),m)-interband_polarizability(-w,epsilon.conj(),base)
    np.testing.assert_allclose(negative,addition.conj(),atol=1e-12)
    # Complex-frequency poles of the damped mode lie in the lower half-plane.
    assert np.max(np.roots([1.,1j*.0074,-.1**2]).imag)<0

@pytest.mark.parametrize('metal',['Ag','Au'])
def test_zero_mode_preserves_published_material_response(metal):
    m=published_material(metal);b=interband_polarizability(.09,1.+1j,m)
    m['finite_cluster_lorentz']=dict(energy_hartree=.1,strength=0.,linewidth_hartree=.0074)
    assert interband_polarizability(.09,1.+1j,m)==b


def test_small_counterterm_reduces_absorption_without_making_the_total_active():
    m=published_material('Au');w=.09;epsilon=1.+1j
    baseline=interband_polarizability(w,epsilon,m)
    m['finite_cluster_lorentz']=dict(energy_hartree=.088,strength=-.002,linewidth_hartree=.0074)
    corrected=interband_polarizability(w,epsilon,m)
    assert 0<corrected.imag<baseline.imag
    np.testing.assert_allclose(corrected-baseline,-.002/(.088**2-w*w-1j*.0074*w),atol=2e-13)
