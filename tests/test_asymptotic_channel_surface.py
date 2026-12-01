import json
import numpy as np
import pytest
from matrix_dvr.asymptotic_surface import AsymptoticBarrierSurface
from matrix_dvr.asymptotic_channels import AsymptoticChannelSurface,fit_asymptotic_channels


def source():
    chart=AsymptoticBarrierSurface(np.zeros(4),.2,1.1,0.,1.,(-5.,6.))
    c=np.array([[[1200.,120.],[120.,900.]],[[30.,20.],[20.,-40.]],
        [[-100.,40.],[40.,-90.]],[[15.,-10.],[-10.,5.]]])
    model=AsymptoticChannelSurface(chart,c,np.diag([0.,400.]),np.diag([80.,550.]),'fixed test basis')
    x=np.linspace(-5.,6.,35)
    return model,x,model.evaluate(x)


def test_coupled_matrix_fit_exact_limits_and_operator_gate():
    model,x,y=source()
    fit,control=fit_asymptotic_channels(x,y,left_matrix_cm=model.left_matrix_cm,
        right_matrix_cm=model.right_matrix_cm,basis_id=model.basis_id,degree=3,sample_budget=35,
        validation_indices=[4,10,17,23,30],max_validation_error_cm=.001)
    np.testing.assert_allclose(fit.evaluate(x),y,atol=1e-6)
    np.testing.assert_allclose(fit.evaluate([-1e6,1e6]),[model.left_matrix_cm,model.right_matrix_cm],atol=0.)
    assert control['maximum_validation_operator_error_cm']<.001
    assert control['common_shape_uses_all_matrix_entries']
    assert control['QM_evaluations_for_generated_grid']==0


def test_offdiagonal_holdout_is_not_hidden_by_correct_trace():
    model,x,y=source();y[10,0,1]+=100;y[10,1,0]+=100
    with pytest.raises(ValueError,match='held-out operator'):
        fit_asymptotic_channels(x,y,left_matrix_cm=model.left_matrix_cm,
            right_matrix_cm=model.right_matrix_cm,basis_id=model.basis_id,degree=3,
            sample_budget=35,validation_indices=[10],max_validation_error_cm=1.)


def test_existing_keymaker_frozen_matrix_dispatch(tmp_path):
    from matrix_dvr.analytic_surface import run_analytic_surface_request
    model,x,y=source()
    r=dict(schema='matrix.dvr.analytic_surface_request.v1',family='asymptotic_channel_matrix',
        state_identity='synthetic reference',transverse_basis_id=model.basis_id,
        kinetic_coordinate='constant_mass_weighted',coordinate_units='bohr_sqrt_amu',
        basis_representation='fixed_transverse_wavefunctions',transverse_kinetic_included=True,training_coordinates=x[:,None].tolist(),
        channel_matrices_cm=y.real.tolist(),left_limit_matrix_cm=model.left_matrix_cm.real.tolist(),
        right_limit_matrix_cm=model.right_matrix_cm.real.tolist(),degree=3,sample_budget=35,
        validation_indices=[4,10,17,23,30],max_validation_error_cm=.001,
        grid_axes=[np.linspace(-7.,8.,201).tolist()],asymptotic_extrapolation=True)
    p=tmp_path/'request.json';p.write_text(json.dumps(r));report=json.loads(run_analytic_surface_request(p).read_text())
    data=np.load(report['artifact'])
    np.testing.assert_allclose(data['potential_cm'],model.evaluate(data['coordinates']),atol=1e-6)
    assert report['transverse_basis_id']==model.basis_id
    assert report['QM_evaluations_for_generated_grid']==0


def test_complete_owner_request_and_artifact_integrity(tmp_path):
    from matrix_dvr.analytic_surface import run_analytic_surface_request
    from matrix_kinetics import run_coupled_operator_request
    model,x,y=source()
    fit_request=dict(schema='matrix.dvr.analytic_surface_request.v1',family='asymptotic_channel_matrix',
        state_identity='finite test Hamiltonian',transverse_basis_id=model.basis_id,
        kinetic_coordinate='constant_mass_weighted',coordinate_units='bohr_sqrt_amu',
        basis_representation='fixed_transverse_wavefunctions',transverse_kinetic_included=True,
        training_coordinates=x.tolist(),channel_matrices_cm=y.real.tolist(),
        left_limit_matrix_cm=model.left_matrix_cm.real.tolist(),right_limit_matrix_cm=model.right_matrix_cm.real.tolist(),
        degree=3,sample_budget=35,validation_indices=[4,10,17,23,30],max_validation_error_cm=.001,
        grid_axes=[np.linspace(-12.,12.,301).tolist()],asymptotic_extrapolation=True)
    f=tmp_path/'fit.json';f.write_text(json.dumps(fit_request));report=run_analytic_surface_request(f)
    request=dict(schema='matrix.kinetics.coupled_operator_request.v1',state_identity=fit_request['state_identity'],
        transverse_basis_id=model.basis_id,energy_origin='finite synthetic operator zero',
        analytic_fit_report=str(report),numerical_controls=dict(domain=[-12.,12.],spatial_steps=[.08,.04],
            energies_cm=np.linspace(0.,4000.,401).tolist(),temperatures_K=[100.,200.],relative_tolerance=.01),
        statistical_completion=dict(primary_mode_ids=['primary'],required_mode_ids=['primary','bath'],
            sectors=[dict(name='SAM',mode_ids=['bath'],independence_certified=True,zero_point_cm=50.,
                excitation_energies_cm=[0.,200.],state_count_weights=[1.,3.])],
            log_reactant_partition=[0.,0.],path_degeneracy=1.))
    p=tmp_path/'propagate.json';p.write_text(json.dumps(request))
    result=json.loads(run_coupled_operator_request(p).read_text())
    assert result['qualification']['numerical_operator_qualified']
    assert result['statistical_components_added']
    assert all(k>0 for k in result['finite_model_rates']['rates_s1'])
    assert result['molecular_rate_qualified'] is False
    request['statistical_completion']['required_mode_ids'].append('missing')
    p.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='ledger is incomplete'):
        run_coupled_operator_request(p)
    artifact=json.loads(report.read_text())['artifact']
    with open(artifact,'ab') as handle:handle.write(b'changed')
    with pytest.raises(ValueError,match='fingerprint'):
        run_coupled_operator_request(p)
