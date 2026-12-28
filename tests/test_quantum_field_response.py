"""General full-response fields: conservation, optical closure and protocol IO."""
import json
import numpy as np
import pytest
from matrix_trinity.quantum_field_response import saved_quantum_field_model,run_quantum_field_protocol,run_quantum_sers_protocol,induced_density_diagnostics


def archive():
    rng=np.random.default_rng(42);n=4
    first=rng.normal(size=(3,n,n));first=(first+first.transpose(0,2,1))*.05
    second=np.zeros((3,3,n,n))
    for k in range(3):second[k,k]=np.eye(n)*.3
    io=np.array([0,0,1,1]);va=np.array([2,3,2,3])
    d=-np.sqrt(2)*first[:,io,va].T
    return dict(a_hartree=np.diag([.8,1.,1.2,1.4]),b_hartree=np.eye(n)*.04,
        dipole_vertices_au=d,coefficients=np.eye(n),occupied_index=io,virtual_index=va,
        overlap=np.eye(n),first_moments=first,second_moments=second,
        sites_bohr=np.array([[-1.,0.,0.],[1.,0.,0.]]),orbital_atom=np.array([0,0,1,1]),
        tensor_coverage=np.array('complete_cartesian'),exact_field_operators=-first[None])


@pytest.mark.parametrize('approximation',['tda','full'])
def test_spatial_fields_keep_complex_alpha_and_charge(approximation):
    model=saved_quantum_field_model(archive(),approximation=approximation)
    result=model.fields([.2,.3],.01,[[0.,0.,3.]])
    assert result['charge_closure']<1e-13
    assert result['dipole_closure']<1e-13
    expected=np.eye(3)+result['polarizability_bohr3']
    np.testing.assert_allclose(result['fields']['exact_density'][:,0],expected,atol=1e-13)
    assert result['fields']['charge_dipole_quadrupole'].shape==(2,1,3,3)


def test_partial_sector_rejected():
    data=archive();data['tensor_coverage']=np.array('partial')
    with pytest.raises(ValueError,match='partial symmetry'):
        saved_quantum_field_model(data)


def test_density_closure_keeps_all_offdiagonal_optical_components():
    data=archive();model=saved_quantum_field_model(data)
    result=model.fields([.2],.01,[[0.,0.,3.]])
    assert abs(result['polarizability_bohr3'][0,1,0])>1e-5
    assert result['dipole_closure']<1e-13
    assert result['optical_closure']<1e-13
    amplitudes=model.response.configuration_response(np.array([.2]),.01)
    c=model.coefficients;io=model.occupied;va=model.virtual
    half=(c[:,io]*amplitudes[0,:,0])@c[:,va].T/np.sqrt(2.)
    density=half+half.T
    check=induced_density_diagnostics(density,model.overlap,model.first_moments,
        model.sites_bohr,result['charges'][0,0],result['dipoles_bohr'][0,0],
        optical_column=result['polarizability_bohr3'][0,:,0])
    assert check['dipole_closure']<1e-13
    np.testing.assert_allclose(check['ao_dipole'],check['atomic_dipole'],atol=1e-13)


def test_wrong_optical_tensor_is_still_rejected():
    from dataclasses import replace
    model=saved_quantum_field_model(archive());original=model.response
    class InconsistentResponse:
        def configuration_response(self,*args):return original.configuration_response(*args)
        def polarizability(self,*args):
            alpha=original.polarizability(*args).copy();alpha[:,1,0]+=.01;return alpha
    with pytest.raises(ValueError,match='optical tensor'):
        replace(model,response=InconsistentResponse()).fields([.2],.01,[[0.,0.,3.]])


def test_keymaker_ready_request_and_stokes_frequency_guard(tmp_path):
    np.savez(tmp_path/'response.npz',**archive())
    laser=514.5;shifts=np.array([1000.,1500.])
    waves=np.r_[laser,1e7/(1e7/laser-shifts)]
    request=dict(schema='matrix.trinity.quantum_field_response.v1',backend='saved_quantum',
        response_archive='response.npz',approximation='full',wavelength_nm=waves.tolist(),
        damping_hartree=.0037,probes_bohr=[[0.,0.,3.]],checkpoint='response-cache')
    (tmp_path/'field.json').write_text(json.dumps(request))
    result=run_quantum_field_protocol(tmp_path/'field.json')
    assert result['new_scf'] is False
    rows=[dict(mode=k+1,shift_cm=float(v),tensor=np.stack((np.eye(3),np.eye(3)*.1),axis=-1).tolist())
          for k,v in enumerate(shifts)]
    raman=dict(schema='matrix.trinity.raman_tensors.v1',units='angstrom^2/sqrt(amu)',
        laser_nm=laser,damping_hartree=.0037,response_approximation='full',modes=rows)
    (tmp_path/'raman.json').write_text(json.dumps(raman))
    sers=dict(schema='matrix.trinity.quantum_spatial_sers.v1',field_request='field.json',
        raman_tensors='raman.json',incident=[[0,0],[0,0],[1,0]],reciprocal=[[0,0],[0,0],[1,0]],temperature_k=298.)
    (tmp_path/'sers.json').write_text(json.dumps(sers))
    s=run_quantum_sers_protocol(tmp_path/'sers.json')
    assert s['metal_response_approximation']=='full'
    assert len(s['variants']['exact_density']['enhancement'])==2
    from matrix_trinity.sers import run_sers_protocol
    assert run_sers_protocol(tmp_path/'sers.json') == s
    request['wavelength_nm'][1]+=.1
    (tmp_path/'field.json').write_text(json.dumps(request))
    with pytest.raises(ValueError,match='every individual Stokes'):
        run_quantum_sers_protocol(tmp_path/'sers.json')
