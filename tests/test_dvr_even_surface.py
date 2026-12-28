import json

import numpy as np
import pytest

from matrix_dvr.analytic_surface import fit_analytic_surface, run_analytic_surface_request


@pytest.mark.parametrize('degree', [6, 8])
def test_even_double_well_held_out_and_generated_nodes(tmp_path, degree):
    q = np.linspace(-2., 2., 13)
    potential = lambda x: 120*x**4 - 180*x**2 + 3*x**6 + .2*x**8
    request = dict(schema='matrix.dvr.analytic_surface_request.v1',
        training_coordinates=q.tolist(), energies_cm=potential(q).tolist(),
        family='even_chebyshev', degree=degree, sample_budget=13,
        validation_indices=[4, 8], max_validation_error_cm=2. if degree == 6 else 1e-5,
        grid_axes=[np.linspace(-2., 2., 129).tolist()])
    path = tmp_path/'request.json'
    path.write_text(json.dumps(request))
    report = json.loads(run_analytic_surface_request(path).read_text())
    assert report['QM_evaluations_for_generated_grid'] == 0
    with np.load(report['artifact']) as data:
        assert np.all(data['terms'] % 2 == 0)
        np.testing.assert_allclose(data['potential_cm'], data['potential_cm'][::-1], atol=1e-9)
        if degree == 8:
            np.testing.assert_allclose(data['potential_cm'], potential(data['coordinates'][:, 0]), atol=1e-5)


def test_even_fit_rejects_noncentral_domain_and_odd_degree():
    q = np.linspace(-1., 1., 13)
    with pytest.raises(ValueError, match='symmetric'):
        fit_analytic_surface(q + .2, q**2, degree=6, family='even_chebyshev')
    with pytest.raises(ValueError, match='even degree'):
        fit_analytic_surface(q, q**2, degree=7, family='even_chebyshev')
    model = fit_analytic_surface(q, q**2, degree=6, family='even_chebyshev')
    with pytest.raises(ValueError, match='extrapolate'):
        model.evaluate([1.1])
