"""Analytic oscillator and electronic-manifold checks for photophysical rates."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_trinity import (HarmonicVibronicModel,harmonic_vibronic_ti,harmonic_vibronic_correlation,
    harmonic_strength_sum_rule,harmonic_radiative_emission_rate,harmonic_nonradiative_rate,
    sam_vpt2_nonradiative_rate, spin_orbit_mixed_electronic_states)
from matrix_trinity.vibronic_rates import EINSTEIN_A_FACTOR,GOLDEN_RULE_FACTOR
from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field


def oscillator(gap=20000.):
    return HarmonicVibronicModel([1000.],[1000.],[[1.]],[0.],gap,[1.,0.,0.],np.zeros((3,1)))


def test_radiative_zero_zero_einstein_rate_and_positive_photon_cutoff():
    result=harmonic_radiative_emission_rate(oscillator(),maximum_final_quanta=4)
    assert result['rate_s_1']==pytest.approx(EINSTEIN_A_FACTOR*20000**3,rel=1e-12)
    assert result['radiative_lifetime_s']==pytest.approx(1/result['rate_s_1'])
    assert len(result['lines'])==1
    result=harmonic_radiative_emission_rate(oscillator(-20000.),maximum_final_quanta=0)
    assert result['rate_s_1']==0 and result['radiative_lifetime_s'] is None


@pytest.mark.parametrize('temperature',[0.,300.])
@pytest.mark.parametrize('kind',['absorption','emission'])
def test_momentum_insertion_ti_vs_td_and_commutator_sum_rule(temperature,kind):
    m=replace(oscillator(),transition_gradient_dimensionless_au=np.array([[.3+.2j],[.1],[0.]]),
        transition_momentum_dimensionless_au=np.array([[.2j],[.3],[.1j]]))
    ti=harmonic_vibronic_ti(m,temperature_K=temperature,kind=kind,maximum_initial_quanta=6,maximum_final_quanta=8)
    t=np.linspace(0,50,19)
    expected=sum(row['weighted_strength_au2']*np.exp(-1j*row['wavenumber_cm']*PHASE_PER_CM_FS*t) for row in ti['lines'])
    actual=harmonic_vibronic_correlation(m,t,temperature_K=temperature,kind=kind)
    np.testing.assert_allclose(actual['correlation'],expected,atol=1e-12,rtol=1e-12)
    assert ti['diagnostics']['computed_strength_au2']==pytest.approx(harmonic_strength_sum_rule(m,temperature,kind=kind)['total'],abs=1e-12)
    # <x p>=i/2, <p x>=-i/2: coherent position/momentum cross term matters.
    if temperature==0 and kind=='absorption':
        x=m.transition_gradient_dimensionless_au;p=m.transition_momentum_dimensionless_au
        expected=.5*np.sum(abs(x)**2+abs(p)**2)-np.sum(np.imag(x.conj()*p))
        assert harmonic_strength_sum_rule(m)['HT']==pytest.approx(expected)


def test_scalar_golden_rule_ti_td_units_and_channel_population_weights():
    # Degenerate electronic surfaces, identical vibrational modes: one zero-energy line.
    m=oscillator(0.);coupling=2e-5;sigma=100.
    expected=GOLDEN_RULE_FACTOR*coupling**2/(sigma*np.sqrt(2*np.pi))
    a=harmonic_nonradiative_rate(m,[coupling,0,0],method='TI',gaussian_sigma_cm=sigma,maximum_final_quanta=1)
    b=harmonic_nonradiative_rate(m,[coupling,0,0],method='TD',gaussian_sigma_cm=sigma,time_step_fs=1.,time_points=4097)
    assert a['rate_s_1']==pytest.approx(expected,rel=1e-12)
    assert b['rate_s_1']==pytest.approx(expected,rel=1e-12)
    weighted=harmonic_nonradiative_rate(m,[coupling,0,0],channel_weights=[.25,0,0],method='TI',gaussian_sigma_cm=sigma)
    assert weighted['rate_s_1']==pytest.approx(.25*expected)
    with pytest.raises(ValueError,match='linewidth'):harmonic_nonradiative_rate(m,[coupling,0,0],gaussian_sigma_cm=0)
    with pytest.raises(ValueError,match='Nyquist'):harmonic_nonradiative_rate(oscillator(1e7),[coupling,0,0],time_points=33)


def test_nonadiabatic_momentum_operator_has_known_thermal_resonance():
    # At emission gap 1000, p connects upper v=0 with lower v=1 at zero photon energy.
    p=3e-6;sigma=20.
    r=harmonic_nonradiative_rate(oscillator(1000.),[0,0,0],momentum_hartree=[[p],[0],[0]],method='TI',gaussian_sigma_cm=sigma,maximum_final_quanta=3)
    assert r['rate_s_1']==pytest.approx(GOLDEN_RULE_FACTOR*.5*p*p/(sigma*np.sqrt(2*np.pi)),rel=1e-12)


def test_sam_vpt2_golden_rule_harmonic_limit_matches_existing_ti_rate():
    m=oscillator(0.);coupling=2e-5;sigma=100.
    zero3=np.zeros((1,)*3);zero4=np.zeros((1,)*4)
    field=SAMVPT2Field([1000.],zero3,zero4)
    states=[[i] for i in range(5)]
    anharmonic=sam_vpt2_nonradiative_rate(m,field,field,[coupling,0,0],
        kind='absorption',final_states=states,gaussian_sigma_cm=sigma)
    harmonic=harmonic_nonradiative_rate(m,[coupling,0,0],kind='absorption',method='TI',
        gaussian_sigma_cm=sigma,maximum_final_quanta=4)
    assert anharmonic['rate_s_1']==pytest.approx(harmonic['rate_s_1'],rel=1e-13)
    assert anharmonic['rate_s_1']==pytest.approx(
        GOLDEN_RULE_FACTOR*coupling**2/(sigma*np.sqrt(2*np.pi)),rel=1e-13)
    assert anharmonic['diagnostics']['target_space_complete'] is False
    assert anharmonic['diagnostics']['missing_rate_upper_bound_s_1'] is None

    constant=np.array([1e-5,2e-5j,0.])
    gradient=np.array([[.4e-5],[.2e-5j],[0.]])
    momentum=np.array([[.1e-5j],[.3e-5],[0.]])
    channels=[.25,1.,0.]
    mixed=sam_vpt2_nonradiative_rate(m,field,field,constant,
        gradient_hartree=gradient,momentum_hartree=momentum,channel_weights=channels,
        kind='absorption',final_states=[[0],[1],[2]],gaussian_sigma_cm=sigma)
    harmonic_mixed=harmonic_nonradiative_rate(m,constant,
        gradient_hartree=gradient,momentum_hartree=momentum,channel_weights=channels,
        kind='absorption',method='TI',gaussian_sigma_cm=sigma,maximum_final_quanta=2)
    assert mixed['rate_s_1']==pytest.approx(harmonic_mixed['rate_s_1'],rel=1e-13)


def test_sam_vpt2_golden_rule_against_independent_one_dimensional_dvr():
    from scipy.linalg import eigh_tridiagonal
    from scipy.special import voigt_profile

    wi,wf,shift=500.,520.,.25
    initial=SAMVPT2Field([wi],np.array([[[8.]]]),np.array([[[[18.]]]]))
    final=SAMVPT2Field([wf],np.array([[[-6.]]]),np.array([[[[22.]]]]))
    # The common coordinate x gives q_i=sqrt(w_i)x and q_f=sqrt(w_f)x+shift.
    grid=np.linspace(-.28,.28,5601);dx=grid[1]-grid[0]
    kinetic=np.full(len(grid),1./dx**2)
    off_diagonal=np.full(len(grid)-1,-.5/dx**2)
    def dvr(field,frequency,offset):
        q=np.sqrt(frequency)*grid+offset
        potential=.5*frequency*q**2+field.cubic_cm[0,0,0]*q**3/6+field.quartic_cm[0,0,0,0]*q**4/24
        return eigh_tridiagonal(kinetic+potential,off_diagonal,select='i',select_range=(0,6))
    energy_i,states_i=dvr(initial,wi,0.)
    energy_f,states_f=dvr(final,wf,shift)
    gap=float(energy_i[0]-energy_f[0])
    m=HarmonicVibronicModel([wi],[wf],[[1.]],[shift],gap,[1.,0.,0.],np.zeros((3,1)))
    coupling=4e-5;sigma=90.;targets=[[i] for i in range(len(energy_f))]
    result=sam_vpt2_nonradiative_rate(m,initial,final,[coupling,0,0],kind='absorption',
        final_states=targets,gaussian_sigma_cm=sigma)
    independent=0.
    for target,energy in enumerate(energy_f):
        overlap=np.vdot(states_f[:,target],states_i[:,0])
        mismatch=gap+energy-energy_i[0]
        independent+=GOLDEN_RULE_FACTOR*coupling**2*abs(overlap)**2*voigt_profile(mismatch,sigma,0.)
    assert result['rate_s_1']==pytest.approx(independent,rel=.02)
    assert result['diagnostics']['vpt2']['target_space_complete'] is False


def test_sam_vpt2_golden_rule_two_mode_dvr_with_duschinsky_and_mixed_qff():
    from itertools import permutations
    from scipy.sparse import diags, eye, kron
    from scipy.sparse.linalg import eigsh
    from scipy.special import voigt_profile

    wi=np.array([480.,720.]);wf=np.array([510.,680.]);angle=.23
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    def qff(frequencies,cubic_diagonal,quartic_diagonal,mixed_cubic,mixed_quartic):
        cubic=np.zeros((2,)*3);quartic=np.zeros((2,)*4)
        cubic[0,0,0]=cubic_diagonal[0];cubic[1,1,1]=cubic_diagonal[1]
        for key in set(permutations((0,0,1))):cubic[key]=mixed_cubic[0]
        for key in set(permutations((0,1,1))):cubic[key]=mixed_cubic[1]
        quartic[0,0,0,0]=quartic_diagonal[0];quartic[1,1,1,1]=quartic_diagonal[1]
        for key in set(permutations((0,0,1,1))):quartic[key]=mixed_quartic
        return SAMVPT2Field(frequencies,cubic,quartic)
    initial=qff(wi,(1.25,-1.),(0.75,0.625),(.175,-.125),.125)
    final=qff(wf,(-.75,1.),(.6875,.8125),(-.1,.15),.09375)

    # Independent 2D finite-difference DVR in a common mass-weighted chart.
    # The orthogonal Duschinsky rotation changes q_f but leaves the kinetic
    # operator -1/2 Laplacian in this chart.
    axis=np.linspace(-.19,.19,121);dx=axis[1]-axis[0]
    x0,x1=np.meshgrid(axis,axis,indexing='ij')
    points=np.stack((x0.ravel(),x1.ravel()))
    size=len(axis);kinetic=diags([np.full(size,1./dx**2),np.full(size-1,-.5/dx**2),
        np.full(size-1,-.5/dx**2)],[0,-1,1],format='csr')
    laplacian=kron(kinetic,eye(size),format='csr')+kron(eye(size),kinetic,format='csr')
    def dvr(field,frequencies,transform,shift):
        q=np.sqrt(frequencies)[:,None]*(transform@points)+shift[:,None]
        potential=.5*np.sum(frequencies[:,None]*q*q,axis=0)
        potential+=np.einsum('ijk,i...,j...,k...->...',field.cubic_cm,q,q,q,optimize=True)/6
        potential+=np.einsum('ijkl,i...,j...,k...,l...->...',field.quartic_cm,q,q,q,q,optimize=True)/24
        hamiltonian=laplacian+diags(potential,format='csr')
        return eigsh(hamiltonian,k=10,which='SA',tol=1e-10)
    initial_energy,initial_vectors=dvr(initial,wi,np.eye(2),np.zeros(2))
    shift=np.array([.18,-.12])
    final_energy,final_vectors=dvr(final,wf,rotation,shift)
    gap=float(initial_energy[0]-final_energy[0])
    m=HarmonicVibronicModel(wi,wf,rotation,shift,gap,[1.,0.,0.],np.zeros((3,2)))
    occupations=[[0,0],[1,0],[0,1],[2,0],[1,1],[0,2],[3,0],[2,1],[1,2],[0,3]]
    coupling=3e-5;sigma=120.
    result=sam_vpt2_nonradiative_rate(m,initial,final,[coupling,0,0],
        kind='absorption',final_states=occupations,gaussian_sigma_cm=sigma)
    independent=0.;dvr_mismatches=[]
    for target,energy in enumerate(final_energy):
        overlap=np.vdot(final_vectors[:,target],initial_vectors[:,0])
        mismatch=gap+energy-initial_energy[0]
        dvr_mismatches.append(mismatch)
        independent+=GOLDEN_RULE_FACTOR*coupling**2*abs(overlap)**2*voigt_profile(mismatch,sigma,0.)
    np.testing.assert_allclose(result['transitions']['wavenumbers_cm'],dvr_mismatches,atol=3.5)
    assert result['rate_s_1']==pytest.approx(independent,rel=.05)
    reduced=sam_vpt2_nonradiative_rate(m,initial,final,[coupling,0,0],
        kind='absorption',final_states=occupations[:6],gaussian_sigma_cm=sigma)
    assert result['rate_s_1']>=reduced['rate_s_1']
    shifted_model=HarmonicVibronicModel(wi,wf,rotation,shift,gap+80.,[1.,0.,0.],np.zeros((3,2)))
    shifted=sam_vpt2_nonradiative_rate(shifted_model,initial,final,[coupling,0,0],
        kind='absorption',final_states=occupations,gaussian_sigma_cm=sigma)
    narrower=sam_vpt2_nonradiative_rate(m,initial,final,[coupling,0,0],
        kind='absorption',final_states=occupations,gaussian_sigma_cm=60.)
    assert shifted['rate_s_1']!=pytest.approx(result['rate_s_1'],rel=1e-3)
    assert narrower['rate_s_1']!=pytest.approx(result['rate_s_1'],rel=1e-3)
    assert np.linalg.norm(rotation.T@rotation-np.eye(2))<1e-14
    assert result['diagnostics']['target_space_complete'] is False


def test_sam_vpt2_golden_rule_requires_linewidth_and_valid_coupling():
    zero3=np.zeros((1,)*3);zero4=np.zeros((1,)*4)
    field=SAMVPT2Field([1000.],zero3,zero4);m=oscillator(0.)
    with pytest.raises(ValueError,match='linewidth'):
        sam_vpt2_nonradiative_rate(m,field,field,[1e-5,0,0],final_states=[[0]],gaussian_sigma_cm=0.)
    with pytest.raises(ValueError,match='three finite coupling'):
        sam_vpt2_nonradiative_rate(m,field,field,[1e-5,0],final_states=[[0]])


def test_spin_orbit_borrowed_dipole_exact_manifold_and_phase_covariance():
    energies=np.array([0.,.1,.15]);soc=np.zeros((3,3),complex);soc[1,2]=.001j;soc[2,1]=-.001j
    mu=np.zeros((3,3,3),complex);mu[0,0,2]=mu[0,2,0]=1.
    result=spin_orbit_mixed_electronic_states(energies,soc,mu)
    assert abs(result['dipole_au'][0,0,1])==pytest.approx(.001/.05,rel=.001)
    c=result['coefficients'];np.testing.assert_allclose(c.conj().T@(np.diag(energies)+soc)@c,np.diag(result['energies_hartree']),atol=1e-15)
    phase=np.diag(np.exp(1j*np.array([.2,-.4,.7])))
    changed=spin_orbit_mixed_electronic_states(energies,phase.conj().T@soc@phase,np.einsum('pi,apq,qj->aij',phase.conj(),mu,phase))
    np.testing.assert_allclose(abs(changed['dipole_au'])**2,abs(result['dipole_au'])**2,atol=1e-14)
    with pytest.raises(ValueError,match='Hermitian'):spin_orbit_mixed_electronic_states(energies,soc+1j*np.eye(3),mu)


def test_annihilating_operator_at_zero_temperature_has_zero_total_strength():
    m=replace(oscillator(),transition_dipole_au=[0,0,0],transition_gradient_dimensionless_au=[[1],[0],[0]],transition_momentum_dimensionless_au=[[1j],[0],[0]])
    assert harmonic_strength_sum_rule(m)['total']==0
    result=harmonic_vibronic_ti(m)
    assert result['diagnostics']['computed_strength_au2']<1e-28
    assert result['diagnostics']['captured_fraction']==1.
