import json
import numpy as np
import pytest
from matrix_dvr.asymptotic_surface import AsymptoticBarrierSurface,fit_asymptotic_barrier


def samples():
    model=AsymptoticBarrierSurface(np.array([18000.,300.,-1000.,500.]),.3,1.1,300.,0.,(-6.,7.))
    x=np.linspace(-6.,7.,35)
    return model,x,model.evaluate(x)


def test_exact_asymptotes_and_frozen_fit_evaluation():
    original,x,y=samples()
    fit,control=fit_asymptotic_barrier(x,y,left_limit_cm=300.,right_limit_cm=0.,degree=3,
        sample_budget=35,validation_indices=[4,9,16,23,29],max_validation_error_cm=.001)
    np.testing.assert_allclose(fit.evaluate(x),y,atol=1e-6)
    np.testing.assert_allclose(fit.evaluate(np.array([-1e6,1e6])),[300.,0.],atol=0.)
    assert control['new_PES_evaluations_for_generated_grids']==0
    assert control['fit_validated']
    assert fit.evaluate(np.linspace(-10.,10.,401)).shape==(401,)


def test_insufficient_budget_or_bad_holdout_does_not_launch_acquisition():
    _,x,y=samples()
    with pytest.raises(ValueError,match='budget'):
        fit_asymptotic_barrier(x,y,left_limit_cm=300.,right_limit_cm=0.,degree=3,
            sample_budget=30,validation_indices=[9])
    y[9]+=1000.
    with pytest.raises(ValueError,match='held-out'):
        fit_asymptotic_barrier(x,y,left_limit_cm=300.,right_limit_cm=0.,degree=3,
            sample_budget=35,validation_indices=[9],max_validation_error_cm=1.)


def test_analytic_derivatives_and_existing_keymaker_dispatch(tmp_path):
    from matrix_dvr.analytic_surface import run_analytic_surface_request
    original,x,y=samples();step=1e-5
    np.testing.assert_allclose(original.derivative(x),
        (original.evaluate(x+step)-original.evaluate(x-step))/(2*step),atol=1e-5)
    request=dict(schema='matrix.dvr.analytic_surface_request.v1',family='asymptotic_barrier',
        state_identity='synthetic electronic surface',training_coordinates=x[:,None].tolist(),energies_cm=y.tolist(),
        slopes=original.derivative(x).tolist(),sample_budget=35,degree=3,validation_indices=[4,9,16,23,29],
        max_validation_error_cm=.001,left_limit_cm=300.,right_limit_cm=0.,
        grid_axes=[np.linspace(-8.,9.,201).tolist()],asymptotic_extrapolation=True)
    path=tmp_path/'request.json';path.write_text(json.dumps(request))
    report=json.loads(run_analytic_surface_request(path).read_text())
    assert report['QM_evaluations_for_generated_grid']==0
    assert report['state_identity']=='synthetic electronic surface'
    data=np.load(report['artifact'])
    np.testing.assert_allclose(data['potential_cm'],original.evaluate(data['coordinates'][:,0]),atol=1e-5)
