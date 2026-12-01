from copy import deepcopy
import json
import numpy as np
import pytest
from matrix_zaff.radial_from_jet import profile_from_derivatives,InverseDistanceProfile,require_variational_xh_profile


@pytest.mark.parametrize('second,third,fourth',[(.5,-3.,17.),(.5,-3.,14.),(.6,-3.8,18.2),(.7,-3.1,20.)])
def test_jet_depth_and_global_single_well(second,third,fourth):
    p=profile_from_derivatives(1.09,second,third,fourth)
    np.testing.assert_allclose([p.derivative(1.09,k) for k in (2,3,4)],(second,third,fourth),rtol=2e-10,atol=1e-11)
    assert abs(p.derivative(1.09,1))<1e-12
    assert p.dissociation_energy_hartree==pytest.approx(9*second**3/(2*third**2),rel=1e-14)
    assert sum(p.coefficients_hartree)==pytest.approx(p.dissociation_energy_hartree,rel=2e-9)
    assert p.coefficients_hartree[-1]>0
    radii=np.r_[np.linspace(.25,1.08,60),np.linspace(1.10,20.,80)]
    slopes=np.array([p.derivative(r,1) for r in radii])
    assert np.all(slopes[radii<1.09]<0)
    assert np.all(slopes[radii>1.09]>0)
    assert p.energy(1e6)==pytest.approx(p.dissociation_energy_hartree,rel=2e-4)
    restored=InverseDistanceProfile.from_dict(json.loads(json.dumps(p.to_dict())))
    assert restored.to_dict()==p.to_dict()


def test_units_are_covariant_for_same_physical_bond():
    a=.529177210903
    p=profile_from_derivatives(1.09,.5,-3.,17.)
    b=profile_from_derivatives(1.09/a,.5*a*a,-3*a**3,17*a**4,coordinate_unit='bohr')
    np.testing.assert_allclose(p.coefficients_hartree,b.coefficients_hartree,atol=1e-12)
    assert p.energy(1.31)==pytest.approx(b.energy(1.31/a),abs=1e-13)


def test_quartic_and_chosen_depth_cannot_pass_production_gate():
    with pytest.raises(ValueError,match='versioned'):
        require_variational_xh_profile(dict(coefficients=[0,0,.5,-.2,.1]))
    p=profile_from_derivatives(1.09,.5,-3.,17.).to_dict()
    corrupt=deepcopy(p);corrupt['dissociation_energy_hartree']*=1.01
    with pytest.raises(ValueError,match='Morse depth'):require_variational_xh_profile(corrupt)
    corrupt=deepcopy(p);corrupt['coefficients_hartree'][3]*=1.01
    with pytest.raises(ValueError,match='coefficients'):require_variational_xh_profile(corrupt)


def test_radial_construction_owner_has_no_fit_or_depth_override():
    from matrix_architect.radial_profiles import run_radial_profile_protocol,REQUEST_SCHEMA
    request=dict(schema=REQUEST_SCHEMA,source_sha256='a'*64,reference_sha256='b'*64,
        profiles=[dict(coordinate='R(1,4)',equilibrium_distance=1.09,second=.5,third=-3.,fourth=17.,coordinate_unit='angstrom')])
    out=run_radial_profile_protocol(request)
    assert out['additional_electronic_points']==out['radial_fit_points']==0
    request['profiles'][0]['De']=.1
    with pytest.raises(ValueError,match='only'):run_radial_profile_protocol(request)


def test_invalid_reference_cannot_create_an_xh_well():
    for args in ((1.,-.5,-3.,17.),(1.,.5,3.,17.),(-1.,.5,-3.,17.)):
        with pytest.raises(ValueError):profile_from_derivatives(*args)


def test_xh_modal_path_preserves_primitive_products_and_archive_gate(tmp_path):
    from dataclasses import replace
    from matrix_pdvci.local_xh import contracted_xh_dvr_mode
    from matrix_pdvci.archive import save_mode_archive,load_mode_archive
    p=profile_from_derivatives(1.09,.5,-3.,17.)
    r=np.linspace(.64,2.09,121);r-1.09;step=r[1]-r[0]
    n=np.arange(len(r))[:,None]-np.arange(len(r));safe=np.where(n==0,1,n)
    momentum=-1j*np.where(n==0,0.,(-1.)**n/safe)/step
    pp=np.where(n==0,np.pi**2/3,2*(-1.)**n/safe**2)/step**2
    mode=contracted_xh_dvr_mode(p.to_dict(),r,15*pp,label='R(1,4)',
        active_size=2,virtual_size=4,primitive_momentum=momentum,primitive_operators={'p_p':pp})
    assert mode.metadata['coordinate_role']=='XH'
    assert np.max(abs(mode.operators['q2']-mode.operators['q']@mode.operators['q']))>1e-4
    path=save_mode_archive(tmp_path/'mode.npz',mode)
    copy=load_mode_archive(path)
    np.testing.assert_array_equal(copy.operators['p_p'],mode.operators['p_p'])
    damaged=replace(mode,metadata={**mode.metadata,'radial_profile_sha256':'a'*64})
    with pytest.raises(ValueError,match='certified'):save_mode_archive(tmp_path/'bad.npz',damaged)
