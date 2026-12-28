"""Independent avoided-crossing and whole-domain positivity controls."""
import json
import numpy as np
import pytest
from matrix_dvr.even_spectral_pair import EvenSpectralPair, fit_even_spectral_pair
from matrix_dvr.analytic_surface import fit_analytic_surface, run_analytic_surface_request


def energies(q):
    q=np.asarray(q)
    trace=800.+200.*q*q+25*q**4
    gap=np.sqrt((300.-180*q*q)**2+15000*q*q)
    return 10000.+np.column_stack(((trace-gap)/2,(trace+gap)/2))


def test_spectral_invariants_recover_an_independent_avoided_crossing():
    q=np.linspace(-1.5,1.5,13)
    model,origin=fit_even_spectral_pair(q,energies(q),degree=6)
    target=np.linspace(-1.5,1.5,75)
    np.testing.assert_allclose(model.evaluate(target)+origin,energies(target),atol=.01,rtol=0)
    assert model.minimum_squared_gap()>0
    with pytest.raises(ValueError,match='extrapolate'):model.evaluate([1.51])


def test_positive_grid_endpoints_do_not_prove_positive_squared_gap():
    q=np.linspace(-1,1,13)
    polynomial=(q*q-.2)**2-.001
    gap=fit_analytic_surface(q,polynomial,degree=4,family='even_chebyshev')
    trace=fit_analytic_surface(q,np.ones(len(q)),degree=4,family='even_chebyshev')
    model=EvenSpectralPair(trace,gap)
    assert polynomial[0]>0 and polynomial[-1]>0
    assert model.minimum_squared_gap()==pytest.approx(-.001,abs=1e-8)
    with pytest.raises(ValueError,match='clipping'):model.evaluate([np.sqrt(.2)])


def test_registered_owner_qualifies_energy_errors_and_preserves_pair_order(tmp_path):
    q=np.linspace(-1.5,1.5,13)
    request=dict(schema='matrix.dvr.analytic_surface_request.v1',family='even_spectral_pair',
        training_coordinates=q.tolist(),energies_cm=energies(q).tolist(),degree=6,
        sample_budget=13,validation_indices=[4,8],max_validation_error_cm=2.,
        grid_axes=[np.linspace(-1.5,1.5,51).tolist()],output_directory='fit')
    path=tmp_path/'request.json';path.write_text(json.dumps(request))
    result=json.loads(run_analytic_surface_request(path).read_text())
    assert result['status']=='fit_validated'
    assert result['validation_max_error_cm']<.01
    assert result['QM_evaluations_for_generated_grid']==0
    with np.load(result['artifact']) as data:
        assert np.all(data['adiabatic_energies_cm'][:,1]>data['adiabatic_energies_cm'][:,0])
        np.testing.assert_allclose(data['adiabatic_energies_cm'],energies(data['coordinates']),atol=.01)
    request['sample_budget']=12;path.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='sample budget'):run_analytic_surface_request(path)
    request['sample_budget']=13;request['energies_cm'][0][0]+=.01;path.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='reflection'):run_analytic_surface_request(path)
