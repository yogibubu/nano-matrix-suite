"""Independent reference and native derivative checks; run on a compute host."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from matrix_architect.gupta import (
    AG20_ANGULAR_GUPTA, AG20_ANGULAR_THREE_BODY, CLERI_ROSATO_AU,
    GuptaThreeBodyParameters, attach_ag20_angular_cluster, attach_gupta_cluster,
)
from matrix_zaff.gupta import (
    BOHR_TO_ANGSTROM, gupta_energy_gradient,
    gupta_seed_contribution, validate_gupta_clusters,
)
from matrix_zaff.gupta_angular import (
    gupta_angular_function, gupta_three_body_energy_gradient,
    gupta_three_body_hessian_vector_product,
)
from matrix_zaff.seed_runtime import (
    ZAFF_SEED_MODEL_SCHEMA, ZAFF_FAST_RIGID_TORSIONAL_ZOOM, ZaffSeedDynamicsRuntime,
    evaluate_zaff_fast_rigid_torsional_batch_energies,
)

FIXTURES = Path(__file__).parent / 'fixtures/gupta_angular'
XYZ = np.array([[0., 0., 0.], [2.94, .12, 0.], [1.4, 2.6, .18], [.7, .5, 2.8]])


def seed(element, n):
    return dict(schema=ZAFF_SEED_MODEL_SCHEMA, atoms=[element]*n,
        bonds=[], angles=[], torsions=[], charge_response=dict(default_model='frozen_gaussian'),
        nonbonded=dict(short_range_cutoff_angstrom=12., neighbor_list_minimum_atoms=64,
                       fmm_minimum_atoms=256, fmm_precision=1e-10),
        nonbonded_atoms=[dict(atom=i, atomic_charge=0., rmin_half_angstrom=1.5,
                             epsilon_hartree=.0001) for i in range(n)])


def test_angular_interpolation_and_second_derivative():
    h, _, _ = gupta_angular_function(np.array([.5, 0., -.5, -1.]))
    np.testing.assert_allclose(h, AG20_ANGULAR_THREE_BODY.weights_eV, atol=1e-14)
    c = np.array([-.91, -.37, .16, .81]); step = 1e-5
    _, dh, ddh = gupta_angular_function(c)
    plus = gupta_angular_function(c+step); minus = gupta_angular_function(c-step)
    np.testing.assert_allclose(dh, (plus[0]-minus[0])/(2*step), atol=1e-8)
    np.testing.assert_allclose(ddh, (plus[1]-minus[1])/(2*step), atol=1e-7)


@pytest.mark.parametrize('name', ['Ag20_Td.xyz', 'Ag38_TO.xyz', 'Ag38_low.xyz'])
def test_matches_supplied_independent_cluster_code(name):
    spec = importlib.util.spec_from_file_location('reference_gupta_angular', FIXTURES/'reference.py')
    reference = importlib.util.module_from_spec(spec); spec.loader.exec_module(reference)
    xyz = np.loadtxt(FIXTURES/name, skiprows=2, usecols=(1, 2, 3))
    expected_e, expected_g = reference.energy_gradient(xyz)
    e, g = gupta_energy_gradient(xyz, AG20_ANGULAR_GUPTA)
    e3, g3 = gupta_three_body_energy_gradient(xyz, AG20_ANGULAR_GUPTA.r0)
    assert e+e3 == pytest.approx(expected_e, abs=2e-10)
    np.testing.assert_allclose(g+g3, expected_g, atol=2e-10)


def test_cartesian_gradient_hessian_and_invariances():
    p = AG20_ANGULAR_GUPTA; step = 1e-5
    energy, gradient = gupta_three_body_energy_gradient(XYZ, p.r0)
    numeric = np.zeros_like(XYZ)
    for i in range(XYZ.size):
        d = np.zeros(XYZ.size); d[i] = step; d = d.reshape(XYZ.shape)
        numeric.ravel()[i] = (gupta_three_body_energy_gradient(XYZ+d, p.r0)[0]
                             - gupta_three_body_energy_gradient(XYZ-d, p.r0)[0])/(2*step)
    np.testing.assert_allclose(gradient, numeric, atol=2e-8)
    v = np.random.default_rng(42).normal(size=XYZ.shape)
    hv = gupta_three_body_hessian_vector_product(XYZ, v, p.r0)
    numeric_hv = (gupta_three_body_energy_gradient(XYZ+step*v, p.r0)[1]
                  - gupta_three_body_energy_gradient(XYZ-step*v, p.r0)[1])/(2*step)
    np.testing.assert_allclose(hv, numeric_hv, atol=2e-7)
    np.testing.assert_allclose(gradient.sum(0), 0., atol=1e-13)
    np.testing.assert_allclose(np.cross(XYZ, gradient).sum(0), 0., atol=1e-12)
    np.testing.assert_allclose(gupta_three_body_hessian_vector_product(XYZ, np.ones_like(XYZ), p.r0), 0., atol=1e-13)
    assert gupta_three_body_energy_gradient(XYZ+5., p.r0)[0] == pytest.approx(energy, abs=1e-13)
    order = [3, 0, 2, 1]
    np.testing.assert_allclose(gupta_three_body_energy_gradient(XYZ[order], p.r0)[1], gradient[order], atol=1e-13)
    rotation, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    np.testing.assert_allclose(gupta_three_body_energy_gradient(XYZ @ rotation, p.r0)[1], gradient @ rotation, atol=1e-12)
    u = np.random.default_rng(8).normal(size=XYZ.shape)
    hu = gupta_three_body_hessian_vector_product(XYZ, u, p.r0)
    assert np.sum(u*hv) == pytest.approx(np.sum(v*hu), abs=1e-11)


@pytest.mark.parametrize('ratio', [1.15-1e-5, 1.15, 1.15+1e-5, 1.24, 1.33-1e-5, 1.33, 1.33+1e-5])
def test_switch_derivatives_at_boundaries(ratio):
    r0 = AG20_ANGULAR_GUPTA.r0
    xyz = np.array([[0., 0., 0.], [r0*ratio, 0., 0.], [-.3*r0, .8*r0, 0.]])
    v = np.array([[.2, -.1, .3], [1., .4, -.1], [-.2, .2, .1]])
    step = 2e-7
    analytic = gupta_three_body_hessian_vector_product(xyz, v, r0)
    finite = (gupta_three_body_energy_gradient(xyz+step*v, r0)[1]
              - gupta_three_body_energy_gradient(xyz-step*v, r0)[1])/(2*step)
    np.testing.assert_allclose(analytic, finite, atol=4e-6)


@pytest.mark.parametrize('element', ['Ag', 'Au'])
@pytest.mark.parametrize('zoom', [None, ZAFF_FAST_RIGID_TORSIONAL_ZOOM])
def test_full_native_runtime_and_provisional_au(element, zoom):
    base = seed(element, len(XYZ))
    if element == 'Ag':
        model = attach_ag20_angular_cluster(base, range(len(XYZ)))
    else:
        # Synthetic coefficients exercise the Au API, not an Au fitted profile.
        synthetic = GuptaThreeBodyParameters((.002, -.001, .003, -.004), -.07,
            legendre_correction_eV=(.001, -.002, .0003, .0001, .0002),
            coordination_correction_eV=(.07, -.04, .02, -.01, .003))
        model = attach_gupta_cluster(base, range(len(XYZ)), element='Au',
            parameters=CLERI_ROSATO_AU, three_body=synthetic,
            three_body_status='PROVISIONAL', three_body_profile='UNIT_TEST_ONLY')
        assert model['metallic_clusters'][0]['three_body']['parameter_status'] == 'PROVISIONAL'
    assert json.loads(json.dumps(model)) == model
    runtime = ZaffSeedDynamicsRuntime(model, zoom_level=zoom)
    result = runtime.energy_gradient_hessian(XYZ)
    e, g = gupta_seed_contribution(model, XYZ)
    assert result.energy_hartree == pytest.approx(e, abs=1e-12)
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, g, atol=1e-12)
    assert result.execution['gupta_three_body_cluster_count'] == 1
    v = np.random.default_rng(31).normal(size=XYZ.shape); step = 1e-5
    numeric = (runtime.evaluate(XYZ+step*BOHR_TO_ANGSTROM*v).gradient_hartree_per_bohr
               - runtime.evaluate(XYZ-step*BOHR_TO_ANGSTROM*v).gradient_hartree_per_bohr)/(2*step)
    hv = runtime.hessian_vector_product(XYZ, v)
    np.testing.assert_allclose(hv.ravel(), numeric.ravel(), atol=2e-7)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2 @ v.ravel(), hv.ravel(), atol=2e-10)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2, result.hessian_hartree_per_bohr2.T, atol=2e-10)
    if zoom:
        batch = evaluate_zaff_fast_rigid_torsional_batch_energies(model, np.array([XYZ, XYZ+.3]))
        np.testing.assert_allclose(batch, e, atol=1e-12)
    dropped = deepcopy(model); dropped['metallic_clusters'][0].pop('three_body')
    with pytest.raises(ValueError, match='three-body'): validate_gupta_clusters(dropped)


def test_validation_and_no_self_triplets():
    r0 = AG20_ANGULAR_GUPTA.r0
    for xyz in [np.zeros((1, 3)), np.array([[0., 0., 0.], [r0, 0., 0.]])]:
        e, g = gupta_three_body_energy_gradient(xyz, r0)
        assert e == 0.; np.testing.assert_array_equal(g, 0.)
    with pytest.raises(ValueError, match='require'):
        attach_gupta_cluster(seed('Ag', 3), [0, 1, 2], element='Ag', parameters=AG20_ANGULAR_GUPTA)
    for weights, penalty, ron, roff in [((0., 0., 0.), 1., 1., 2.), ((0.,)*4, float('nan'), 1., 2.),
                                      ((0.,)*4, 1., 2., 1.), ((float('nan'),)*4, 1., 1., 2.)]:
        with pytest.raises(ValueError): GuptaThreeBodyParameters(weights, penalty, ron, roff)
    with pytest.raises(ValueError, match='coincide'): gupta_three_body_energy_gradient(np.zeros((3, 3)), r0)


def test_selected_au_profile_and_energy_derivative():
    from matrix_architect.gupta import (
        AU20_38_ANGULAR_THREE_BODY, attach_au20_38_angular_cluster,
    )
    model = attach_au20_38_angular_cluster(seed('Au', len(XYZ)), range(len(XYZ)))
    assert json.loads(json.dumps(model)) == model
    modified = deepcopy(model)
    modified['metallic_clusters'][0]['three_body']['parameters']['coordination_correction_eV'][0] += .001
    with pytest.raises(ValueError, match='paired Au'):
        validate_gupta_clusters(modified)
    x = XYZ*1.1; step = 1e-5
    energy, gradient = gupta_three_body_energy_gradient(x, 2.88, AU20_38_ANGULAR_THREE_BODY)
    numeric = np.zeros_like(x)
    for i in range(x.size):
        plus=x.copy(); minus=x.copy(); plus.flat[i] += step; minus.flat[i] -= step
        numeric.flat[i] = (gupta_three_body_energy_gradient(plus, 2.88, AU20_38_ANGULAR_THREE_BODY)[0]
                          - gupta_three_body_energy_gradient(minus, 2.88, AU20_38_ANGULAR_THREE_BODY)[0])/(2*step)
    assert np.isfinite(energy)
    np.testing.assert_allclose(gradient, numeric, atol=2e-6)


@pytest.mark.parametrize('name', ['Ag20_Td.xyz', 'Ag38_TO.xyz', 'Ag38_low.xyz'])
def test_legacy_ag20_38_author_reference(name):
    from matrix_zaff.gupta import GuptaParameters
    from matrix_zaff.gupta_angular import GuptaThreeBodyParameters
    import importlib.util
    directory = Path(__file__).parent/'fixtures/gupta_angular_current'
    spec = importlib.util.spec_from_file_location('current_ag_reference', directory/'reference.py')
    reference = importlib.util.module_from_spec(spec); spec.loader.exec_module(reference)
    x = np.loadtxt(directory/name, skiprows=2, usecols=(1, 2, 3))
    e, g = reference.energy_gradient(x)
    AG20_38_ANGULAR_GUPTA = GuptaParameters(reference.A, reference.XI, reference.P, reference.Q, reference.R0)
    AG20_38_ANGULAR_THREE_BODY = GuptaThreeBodyParameters(reference.W, reference.K, reference.R_ON, reference.R_OFF)
    ep, gp = gupta_energy_gradient(x, AG20_38_ANGULAR_GUPTA)
    ea, ga = gupta_three_body_energy_gradient(x, AG20_38_ANGULAR_GUPTA.r0, AG20_38_ANGULAR_THREE_BODY)
    assert ep+ea == pytest.approx(e, abs=1e-10)
    np.testing.assert_allclose(gp+ga, g, atol=1e-10)


def test_current_ag_qcd_energies_and_relaxed_gradients():
    from matrix_architect.gupta import AG20_38_ANGULAR_GUPTA, AG20_38_ANGULAR_THREE_BODY, attach_ag20_38_angular_cluster
    data = json.loads((Path(__file__).parent/'fixtures/gupta_ag_qcd/reference.json').read_text())
    assert len(data['records']) == 65
    for row in data['records']:
        for coordinates, energy in [('coordinates_angstrom', 'ff_at_dft_eV'), ('relaxed_coordinates_angstrom', 'ff_relaxed_eV')]:
            x = np.asarray(row[coordinates])
            ep, gp = gupta_energy_gradient(x, AG20_38_ANGULAR_GUPTA)
            ea, ga = gupta_three_body_energy_gradient(x, AG20_38_ANGULAR_GUPTA.r0, AG20_38_ANGULAR_THREE_BODY)
            assert ep+ea == pytest.approx(row[energy], abs=2e-8)
            if coordinates.startswith('relaxed'):
                assert np.max(np.linalg.norm(gp+ga, axis=1)) < 3e-6
    attached = attach_ag20_38_angular_cluster(seed('Ag', len(XYZ)), range(len(XYZ)))
    assert attached['metallic_clusters'][0]['three_body']['profile_id'] == 'AG20_38_GUPTA_ANGULAR_QCD_20261228'
    tampered = deepcopy(attached)
    tampered['metallic_clusters'][0]['three_body']['parameters']['coordination_correction_eV'][1] += .001
    with pytest.raises(ValueError, match='paired Ag'):
        validate_gupta_clusters(tampered)
