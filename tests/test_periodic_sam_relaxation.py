import numpy as np
import pytest
from matrix_trinity.periodic_sam_relaxation import build_periodic_sam_relaxation
from matrix_dvr.msr import periodic_rotor_levels,periodic_rotor_levels_variable_inertia


def test_analytic_elimination_and_periodicity():
    k=np.diag([400.,1600.]);g=np.array([120.,8.]);m=3
    r=build_periodic_sam_relaxation(k,g,periodicity=m,reference_inertia_amu_A2=2.,
        energy_tolerance_cm=1e-8,relative_inertia_tolerance=1e-8)
    phi=np.linspace(0,2*np.pi,91);force=np.sin(m*phi)[:,None]*g/m
    minimum=-np.linalg.solve(k,force.T).T
    energy=.5*np.einsum('ni,ij,nj->n',minimum,k,minimum)+np.sum(force*minimum,axis=1)
    np.testing.assert_allclose(r.potential_correction_cm(phi),energy,atol=1e-12)
    np.testing.assert_allclose(r.potential_correction_cm(phi+2*np.pi/m),energy,atol=1e-12)
    # u'(phi)=-K^-1 g cos(m phi) supplies the relaxed-path inertia.
    tangent=-np.cos(m*phi)[:,None]*np.linalg.solve(k,g)
    np.testing.assert_allclose(r.inertia_correction_amu_A2(phi),np.sum(tangent*tangent,axis=1))


def test_selection_checks_mass_as_well_as_energy():
    r=build_periodic_sam_relaxation(np.diag([.01,1000.]),[.1,1.],periodicity=3,
        reference_inertia_amu_A2=2.)
    assert r.selected_indices==(0,)
    assert r.omitted_energy_bound_cm<=10.
    assert r.omitted_inertia_bound_amu_A2<=.02


def test_local_mixed_hessian_and_schur_curvature_are_reproduced():
    k=np.array([[400.,20.],[20.,900.]]);g=np.array([120.,40.]);m=3
    phi=1e-5;q=np.array([1e-5,0.])
    def potential(angle,u):
        return 300*(1-np.cos(m*angle))+.5*u@k@u+g@u*np.sin(m*angle)/m
    mixed=(potential(phi,q)-potential(phi,-q)-potential(-phi,q)+potential(-phi,-q))/(4*phi*q[0])
    assert mixed==pytest.approx(g[0],rel=1e-6)
    r=build_periodic_sam_relaxation(k,g,periodicity=m,reference_inertia_amu_A2=2.,
        energy_tolerance_cm=1e-10,relative_inertia_tolerance=1e-10)
    assert 2700.-2*m*m*r.energy_amplitude_cm==pytest.approx(2700.-g@np.linalg.solve(k,g))


def test_degenerate_subspace_is_selected_whole_and_rotation_invariant():
    k=np.diag([10.,10.,1000.]);g=np.array([100.,30.,.1])
    angle=.37;v=np.array([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
    a=build_periodic_sam_relaxation(k,g,periodicity=3,reference_inertia_amu_A2=2.)
    b=build_periodic_sam_relaxation(v@k@v.T,v@g,periodicity=3,reference_inertia_amu_A2=2.)
    assert a.selected_indices==(0,1) and b.selected_indices==(0,1)
    assert a.energy_amplitude_cm==pytest.approx(b.energy_amplitude_cm)
    assert a.inertia_amplitude_amu_A2==pytest.approx(b.inertia_amplitude_amu_A2)


def test_zero_coupling_and_invalid_force_or_metric():
    r=build_periodic_sam_relaxation(np.eye(2),np.zeros(2),periodicity=3,reference_inertia_amu_A2=2.)
    assert r.selected_indices==() and r.energy_amplitude_cm==0.
    with pytest.raises(ValueError,match='positive conditional'):
        build_periodic_sam_relaxation(np.diag([-1.,2.]),[1.,1.],periodicity=3,reference_inertia_amu_A2=2.)
    with pytest.raises(ValueError,match='mass metric'):
        build_periodic_sam_relaxation(np.eye(2),[1.,1.],mixed_mass_metric=[2.,0.],periodicity=3,reference_inertia_amu_A2=2.)


def test_mixed_mass_and_full_angle_omission_bound():
    k=np.diag([100.,400.]);g=np.array([30.,4.]);c=np.array([.2,.05]);phi=np.linspace(0,2*np.pi,1001)
    full=build_periodic_sam_relaxation(k,g,mixed_mass_metric=c,periodicity=3,reference_inertia_amu_A2=2.,
        energy_tolerance_cm=1e-12,relative_inertia_tolerance=1e-12)
    reduced=build_periodic_sam_relaxation(k,g,mixed_mass_metric=c,periodicity=3,reference_inertia_amu_A2=2.)
    assert max(abs(full.potential_correction_cm(phi)-reduced.potential_correction_cm(phi)))<=reduced.omitted_energy_bound_cm+1e-12
    assert max(abs(full.inertia_correction_amu_A2(phi)-reduced.inertia_correction_amu_A2(phi)))<=reduced.omitted_inertia_bound_amu_A2+2*reduced.omitted_mixed_inertia_bound_amu_A2+1e-12
    assert min(2.+full.inertia_correction_amu_A2(phi))>0.


def test_variable_inertia_reduces_to_existing_dvr_in_constant_limit():
    phi=np.linspace(0,2*np.pi,2049);potential=7.+300*(1-np.cos(3*phi))
    result=periodic_rotor_levels_variable_inertia(phi,potential,np.full(len(phi),2.),basis_size=41)
    expected=periodic_rotor_levels(2.,3,600.,phi_rad=phi[:-1],potential_cm=potential[:-1],basis_size=41)+7.
    np.testing.assert_allclose(result['levels_cm'],expected,atol=1e-8)


def test_free_variable_inertia_rotor_has_exact_arc_spectrum():
    phi=np.linspace(0,2*np.pi,4097);inertia=2.+.8*np.cos(3*phi)**2
    result=periodic_rotor_levels_variable_inertia(phi,np.full(len(phi),11.),inertia,basis_size=41)
    expected=periodic_rotor_levels(result['effective_moment_amu_A2'],1,0.,basis_size=41)+11.
    np.testing.assert_allclose(result['levels_cm'],expected,atol=1e-8)
    with pytest.raises(ValueError,match='periodic'):
        periodic_rotor_levels_variable_inertia(phi,phi,inertia,basis_size=41)


def test_adiabatic_harmonic_frequency_approaches_exact_full_quadratic_limit():
    from scipy.linalg import eigvalsh
    errors=[]
    for fast in [100.,200.]:
        # Keep the static Schur reduction and let the SAM grow faster.
        coupling=.2*np.sqrt(fast)
        r=build_periodic_sam_relaxation([[fast]],[coupling],periodicity=3,
            reference_inertia_amu_A2=1.,energy_tolerance_cm=1e-12,relative_inertia_tolerance=1e-12)
        exact=eigvalsh(np.array([[1.,coupling],[coupling,fast]]))[0]
        effective=(1.-18*r.energy_amplitude_cm)/(1.+r.inertia_amplitude_amu_A2)
        errors.append(abs(effective/exact-1))
    assert errors[0]<1e-5 and errors[1]<errors[0]/3.5
