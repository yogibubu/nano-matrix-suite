"""Independent tests of the explicitly selected even scalar fit families."""
import hashlib
import json

import numpy as np
import pytest

from matrix_dvr.even_scalar_surface import EvenScalarSurface, fit_even_scalar_surface
from matrix_dvr.analytic_surface import read_qualified_analytic_surface


def reference(q, family):
    z=np.asarray(q)**2
    if family=='even_rational_6_4':
        return 42.+z*(3.+7.*z+2.*z*z)/(1.+4.*z+3.*z*z)
    return 42.+3.*z+2.*z*z-.2*z*z*z


@pytest.mark.parametrize('family',['even_rational_6_4','even_piecewise_c2'])
def test_known_even_functions_and_dense_parity(family):
    q=np.linspace(-1.,1.,15);model=fit_even_scalar_surface(q,reference(q,family),family=family)
    x=np.linspace(-1.,1.,201)
    np.testing.assert_allclose(model.evaluate(x),reference(x,family),atol=2e-12,rtol=2e-12)
    np.testing.assert_array_equal(model.evaluate(x),model.evaluate(-x))
    with pytest.raises(ValueError,match='extrapolate'):model.evaluate([1.01])


def test_rational_full_domain_pole_check_catches_a_double_root_between_samples():
    model=EvenScalarSurface('even_rational_6_4',1.,0.,np.array([1.,0.,0.,-4.,4.]),np.empty(0))
    with pytest.raises(ValueError,match='pole'):model.shape_audit()


@pytest.mark.parametrize('family',['even_rational_6_4','even_piecewise_c2'])
def test_standard_keymaker_qualifies_and_reloads_both_families(tmp_path,family):
    from matrix_gui.keymaker_cli import run
    q=np.linspace(-1.,1.,15)
    request=dict(schema='matrix.dvr.analytic_surface_request.v1',family=family,
        training_coordinates=q.tolist(),energies_cm=reference(q,family).tolist(),
        sample_budget=len(q),validation_indices=[5,9],max_validation_error_cm=1e-6,
        grid_axes=[np.linspace(-1.,1.,61).tolist()],output_directory='fit')
    p=tmp_path/'request.json';p.write_text(json.dumps(request))
    assert run(['--analytic-dvr-fit',str(p)])==0
    receipt=tmp_path/'fit/analytic_surface_result.json';report=json.loads(receipt.read_text())
    assert report['policy_id']=='dvr-sparse-analytic-fit.v2'
    assert report['independent_sample_count']==8
    assert report['QM_evaluations_for_generated_grid']==0
    surface=read_qualified_analytic_surface(receipt,hashlib.sha256(receipt.read_bytes()).hexdigest())
    np.testing.assert_allclose(surface.evaluate(q),reference(q,family),atol=2e-12)
    request['validation_indices']=[5];p.write_text(json.dumps(request))
    assert run(['--analytic-dvr-fit',str(p)])==2
    report['policy_sha256']='0'*64;receipt.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='policy fingerprint'):
        read_qualified_analytic_surface(receipt,hashlib.sha256(receipt.read_bytes()).hexdigest())


def test_failed_heldout_data_are_not_accepted_as_an_interpolating_solution(tmp_path):
    from matrix_dvr.analytic_surface import run_analytic_surface_request
    q=np.linspace(-1.,1.,15);y=reference(q,'even_piecewise_c2');y[[5,9]]+=10.
    p=tmp_path/'request.json';p.write_text(json.dumps(dict(schema='matrix.dvr.analytic_surface_request.v1',
        family='even_piecewise_c2',training_coordinates=q.tolist(),energies_cm=y.tolist(),
        sample_budget=len(q),validation_indices=[5,9],max_validation_error_cm=1e-6,
        grid_axes=[q.tolist()],output_directory='fit')))
    with pytest.raises(ValueError,match='held-out'):run_analytic_surface_request(p)
    assert not (tmp_path/'fit/analytic_surface_result.json').exists()
