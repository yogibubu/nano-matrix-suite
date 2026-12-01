"""LAM statistical sectors and explicitly declared endpoint channels."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from freeze_reference_sctst_sct import complete_statistics
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_kinetics.advanced_tunneling import SCTPath,sct_log_transmission,HC_OVER_KB_CM_K
from matrix_rovib.statistical_convolution import convolve_discrete_measure


def source():
    s=np.linspace(-2,2,21);V=np.linspace(1000.,0.,21)
    return dict(arc_bohr_sqrt_amu=s,adiabatic_potential_cm=V,effective_mass_ratio=np.ones(len(s)),
        turning_distance_bohr_sqrt_amu=np.ones(len(s)),curvature_norm=np.zeros(len(s)),
        transverse_energy_model='synthetic',basis_id='endpoint-control',allow_subbarrier_extrema=True)


def test_endpoint_maximum_requires_explicit_opt_in():
    with pytest.raises(ValueError):SCTPath(**source())
    p=SCTPath(**source(),allow_endpoint_maximum=True)
    assert sct_log_transmission(p,1200.)==pytest.approx(0.)
    assert sct_log_transmission(p,1000.)==-np.inf
    with pytest.raises(ValueError,match='boolean'):SCTPath(**source(),allow_endpoint_maximum=1)


def test_LAM_ground_shift_is_counted_once():
    measure=np.r_[np.zeros(4),np.linspace(.1,1.,40)]
    # Put the ground in the source, then convolve excitations, or put the
    # absolute LAM energies in the convolution: the same final measure.
    shifted=np.r_[np.zeros(6),measure]
    a=convolve_discrete_measure(shifted,5.,[0.,20.,80.],[1.,2.,1.],algorithm='positive_direct')
    b=convolve_discrete_measure(measure,5.,[30.,50.,110.],[1.,2.,1.],algorithm='positive_direct')
    np.testing.assert_array_equal(a,b)


def calculation(extra=(),output=None):
    states=np.arange(2,dtype=int)[:,None];E=np.arange(0.,12000.1,5.)
    table=expit((E[None,:]-1000.-1500.*states)/70.)[:,None,:]
    d=dict(states=states,T=np.array([300.,600.]),origin=0.,model=HDCPolynomialEnergy(0.,np.array([1500.]),np.zeros((1,1))),
        maximum=1,weights=np.ones((3,len(states))),keep=np.ones(len(states),bool),
        rotation_energy=np.array([0.,137.5]),rotation_weights=np.array([1.,3.]),
        extra_spectral_sectors=extra,logden=np.zeros(2),logvolume=np.zeros(2),case='LAM-control')
    if output is not None:d['output_directory']=output
    return complete_statistics(d,E,table,save_spectra=output is not None)


def test_extra_LAM_sector_has_the_exact_canonical_partition_factor():
    sector=dict(label='LAM',energies_cm=np.array([0.,40.,100.]),weights=np.array([1.,2.,1.]))
    old=calculation();new=calculation([sector]);beta=HC_OVER_KB_CM_K/np.array([300.,600.])
    factor=np.exp(-beta[:,None]*sector['energies_cm'])@sector['weights']
    np.testing.assert_allclose(new['rates']/old['rates'],factor[None,:],rtol=3e-15)


def test_explicit_SAM_LAM_rotation_convolution_matches_canonical(tmp_path):
    sector=dict(label='LAM',energies_cm=np.array([0.,40.,100.]),weights=np.array([1.,2.,1.]))
    result=calculation([sector],tmp_path)
    assert np.max(abs(result['microcanonical_canonical_relative_difference']))<1e-4
    stored=np.load(tmp_path/'statistical_spectra.npz')
    assert str(stored['extra_sector_labels'])=='["LAM"]'
    assert np.all(stored['rovibrational_cumulative_probability']>=0)


def test_joint_reactive_domain_uses_complete_shells_and_no_sign_repair(monkeypatch):
    import compute_reference_lam_rates as owner
    nf=SimpleNamespace(field=SimpleNamespace(signed_frequencies_cm=np.array([-100.,200.,300.])))
    def model(form,I):return HDCPolynomialEnergy(1000.+100*I+5*I*I,np.array([200.-60*I,300.]),np.zeros((2,2)))
    monkeypatch.setattr(owner,'production_model',model)
    (shell,states,A,B,C),audit=owner.occupation_domain(nf,3)
    assert shell==1 and len(states)==3
    assert np.all(B>0) and audit[2]['nonpositive_slope_states']==1
    # All higher states remain represented by the existing harmonic reservoirs.
    from matrix_trinity.statistical_partition import matched_occupation_partition
    beta=np.array([.01]);part=matched_occupation_partition(model(nf,0),inverse_temperatures=beta,max_total_quanta=shell)
    exact=-1000*beta-np.log1p(-np.exp(-beta[:,None]*[200.,300.])).sum(axis=1)
    np.testing.assert_allclose(part['log_partition'],exact,atol=1e-14)
