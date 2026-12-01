"""Independent Code Ocean weights/physics qualification (large external fixture)."""
import json
import os
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.nn_xtb import NNXTBOverlay, _MATRIX_SHIFT_FACTORS
from matrix_gfn2.nn_xtb_hessian import NNAnalyticResponse


@pytest.mark.parametrize('neutral_atm', [False, True])
def test_extended_d4_analytic_parameter_blocks(neutral_atm):
    from dataclasses import replace
    from matrix_gfn2.dispersion import (
        prepare_d4_geometry, d4_two_body, atm_three_body_energy,
        atm_three_body_energy_charge_derivative_dense,
        d4_global_parameter_partials_dense, d4_global_head_adjoint_direction_dense,
    )
    calc = GFN2Calculator(['O','H','H'])
    xyz = np.array([[0.,0.,0.],[3.5,.2,1.],[-2.,3.,.4]])
    q = np.array([-.4,.2,.2])
    cn = np.array([1.8,.9,.8])
    params = replace(calc._d4_parameters, s6=.93, s10=-.08, neutral_atm=neutral_atm)
    direction = {'a1':.04,'a2':-.03,'s6':.06,'s8':.07,'s9':.09,'s10':-.05}
    dq = np.array([.03,-.01,-.02])
    dx = np.array([[.01,.02,-.01],[.03,-.04,.02],[-.03,.01,-.02]])
    dcn = np.array([.05,-.01,.02])
    def state(x, charges, coordination, p):
        prepared = prepare_d4_geometry(x, coordination, calc._d4_models, p)
        pair = d4_two_body(x,charges,coordination,calc._d4_models,p,prepared=prepared)
        atm_pair = (d4_two_body(x,np.zeros(3),coordination,calc._d4_models,p,prepared=prepared)
                    if p.neutral_atm else pair)
        energy = pair.energy_hartree + atm_three_body_energy(x,atm_pair.c6,atm_pair.c8,s9=p.s9,a1=p.a1,a2=p.a2)
        partials = d4_global_parameter_partials_dense(x,pair,p,prepared)
        return energy, partials, pair, prepared
    _, partials, pair, prepared = state(xyz,q,cn,params)
    if neutral_atm:
        total, _, _, _ = state(xyz,q,cn,params)
        atm_energy, potential = atm_three_body_energy_charge_derivative_dense(
            xyz,q,cn,calc._d4_models,params,pair,
        )
        np.testing.assert_allclose(atm_energy,total-pair.energy_hartree,atol=1e-16)
        np.testing.assert_array_equal(potential,np.zeros(3))
    step = 1e-5
    for name, expected in partials.items():
        upper = state(xyz,q,cn,replace(params,**{name:getattr(params,name)+step}))[0]
        lower = state(xyz,q,cn,replace(params,**{name:getattr(params,name)-step}))[0]
        np.testing.assert_allclose(expected,(upper-lower)/(2*step),atol=2e-10,rtol=2e-6)
    actual = d4_global_head_adjoint_direction_dense(
        xyz,q,dq,cn,calc._d4_models,params,pair,prepared,direction,
        coordinate_direction=dx,coordination_direction=dcn,
    )
    def trial(sign):
        p = replace(params,**{k:getattr(params,k)+sign*step*v for k,v in direction.items()})
        return state(xyz+sign*step*dx,q+sign*step*dq,cn+sign*step*dcn,p)[1]
    upper, lower = trial(1), trial(-1)
    for name, expected in actual.items():
        np.testing.assert_allclose(expected,(upper[name]-lower[name])/(2*step),atol=2e-10,rtol=2e-6)


def test_native_coordination_torch_preserves_second_derivatives():
    torch = pytest.importorskip('torch')
    from matrix_gfn2.kernels import batched_gfn2_coordination
    xyz = torch.tensor([[0.,0.,0.],[1.5,.1,1.],[-1.3,0.,1.1]],dtype=torch.float64,requires_grad=True)
    radii = torch.tensor([1.2,.6,.6],dtype=torch.float64,requires_grad=True)
    value = batched_gfn2_coordination(xyz,radii,backend='torch')
    np.testing.assert_allclose(value.detach(),batched_gfn2_coordination(xyz.detach().numpy(),radii.detach().numpy()),atol=2e-15)
    assert torch.autograd.gradcheck(lambda x,r:batched_gfn2_coordination(x,r,backend='torch'),(xyz,radii))
    assert torch.autograd.gradgradcheck(lambda x,r:batched_gfn2_coordination(x,r,backend='torch'),(xyz,radii))


@pytest.fixture(scope='module')
def official():
    path = os.environ.get('MATRIX_OFFICIAL_NNXTB_MODEL')
    if not path:
        pytest.skip('set MATRIX_OFFICIAL_NNXTB_MODEL to the exported official manifest')
    return NNXTBOverlay(path)


def calculator(overlay, numbers, charge=0):
    from matrix_gfn2.parameters import load_gfn2_parameters
    elements = load_gfn2_parameters().elements
    calc = GFN2Calculator([elements[int(z)].symbol for z in numbers], charge=charge)
    calc.nn_overlay, calc.nn_enabled = overlay, True
    return calc


def test_official_manifest_rejects_unknown_semantics(tmp_path):
    pytest.importorskip('torch')
    from matrix_gfn2.nn_xtb import GFN2NNFormatError
    path = tmp_path/'wrong.json'
    path.write_text(json.dumps({'format':'MATRIX-NNXTB-CodeOcean','version':1,
                               'parameter_profile':'moving-basis'}))
    with pytest.raises(GFN2NNFormatError,match='Unsupported official'):
        NNXTBOverlay(path)


def test_official_predictions_are_immutable_and_cached(official):
    xyz = np.array([[0.,0.,0.],[1.45,0.,1.],[-1.45,0.,1.]])
    first = official.matrix_parameter_shifts([8,1,1],xyz)
    expected = first['shell.h0exp'].copy()
    with pytest.raises(ValueError):
        first['shell.h0exp'][0,0] = 99.
    first.pop('shell.h0exp')
    with patch.object(official,'parameter_shifts',side_effect=AssertionError('unexpected recomputation')):
        second = official.matrix_parameter_shifts([8,1,1],xyz.copy())
    np.testing.assert_array_equal(second['shell.h0exp'],expected)
    assert second.profile == 'codeocean-v1'


def test_official_weights_reused_and_changed_file_rejected(official, tmp_path):
    torch = pytest.importorskip('torch')
    from matrix_gfn2.nn_xtb import GFN2NNFormatError

    repeated = NNXTBOverlay(official.encoder.path)
    assert repeated.encoder.model is official.encoder.model

    model_path = tmp_path / 'small.torchscript.pt'
    layer = torch.nn.Linear(1, 1, bias=False).double()
    torch.jit.trace(layer, torch.ones((1, 1), dtype=torch.float64)).save(str(model_path))
    manifest = dict(official.encoder.manifest)
    manifest['encoder'] = model_path.name
    manifest['encoder_sha256'] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest_path = tmp_path / 'small.json'
    manifest_path.write_text(json.dumps(manifest))
    first = NNXTBOverlay(manifest_path)
    second = NNXTBOverlay(manifest_path)
    assert first.encoder.model is second.encoder.model

    with torch.no_grad():
        layer.weight.add_(1.)
    torch.jit.trace(layer, torch.ones((1, 1), dtype=torch.float64)).save(str(model_path))
    with pytest.raises(GFN2NNFormatError, match='checksum mismatch'):
        NNXTBOverlay(manifest_path)


def test_official_curvature_reuses_one_graph(official):
    xyz = np.array([[0., 0., 0.], [1.45, 0., 1.], [-1.45, 0., 1.]])
    adjoints = {
        'global.s6': np.array([[0.37]]),
        'atom.rcov': np.array([[0.12], [-0.08], [0.05]]),
    }
    matrix = official.parameter_shift_curvature_matrix([8, 1, 1], xyz, adjoints)
    assert matrix.shape == (9, 9)
    np.testing.assert_allclose(matrix, matrix.T, atol=2e-12, rtol=0)
    for column in (0, 7):
        direction = np.eye(9)[column].reshape(3, 3)
        _, expected = official.parameter_shift_vjp(
            [8, 1, 1], xyz, adjoints, hessian_direction=direction,
        )
        np.testing.assert_allclose(matrix[:, column], expected.ravel(), atol=2e-12, rtol=0)


def test_official_batch_keeps_native_nn_surface(official):
    xyz = np.array([[0.,0.,0.],[.758602,0.,.504284],[-.758602,0.,.504284]])
    batch = np.stack([xyz, xyz * 1.02])
    calc = calculator(official,[8,1,1])
    serial = calc.evaluate_batch(batch,workers=1,retain_electronic_state=False)
    parallel = calc.evaluate_batch(batch,workers=2,retain_electronic_state=False)
    for a,b in zip(serial,parallel):
        np.testing.assert_allclose(a.energy_hartree,b.energy_hartree,atol=2e-12,rtol=0)
        np.testing.assert_allclose(a.gradient_hartree_per_bohr,b.gradient_hartree_per_bohr,atol=2e-11,rtol=0)
    assert abs(serial[0].energy_hartree-GFN2Calculator(['O','H','H']).evaluate(xyz).energy_hartree) > 1e-3


@pytest.mark.parametrize('index', range(6))
def test_official_encoder_values_gradient_curvature(official, index):
    import torch

    fixture = Path(official.encoder.path).parent/'encoder-fixtures.npz'
    if not fixture.exists():
        pytest.skip('independent reference encoder fixtures not supplied')
    with np.load(fixture) as data:
        x = torch.tensor(data[f'{index}_positions'] * ANGSTROM_TO_BOHR, requires_grad=True)
        actual = official.encoder.predict_torch(data[f'{index}_numbers'], x)
        for value, name in zip(actual, ('atom', 'global')):
            np.testing.assert_allclose(value.detach(), data[f'{index}_{name}'], atol=2e-13, rtol=2e-12)
        weights = tuple(torch.linspace(-1, 1, v.numel(), dtype=torch.float64).reshape(v.shape) for v in actual)
        grad = torch.autograd.grad(sum((a*w).sum() for a,w in zip(actual,weights)), x, create_graph=True)[0]
        direction = torch.cos(torch.arange(x.numel(), dtype=torch.float64).reshape(x.shape))
        curvature = torch.autograd.grad((grad*direction).sum(), x)[0]
        np.testing.assert_allclose(grad.detach()*ANGSTROM_TO_BOHR, data[f'{index}_gradient'], atol=2e-12, rtol=2e-11)
        np.testing.assert_allclose(curvature.detach()*ANGSTROM_TO_BOHR**2, data[f'{index}_curvature'], atol=2e-11, rtol=2e-10)


@pytest.mark.parametrize('block', ('geometry', 'parameters'))
def test_official_stationary_head_response(official, block):
    xyz = np.array([[.02,.01,-.063],[.762,.03,.535],[-.742,-.02,.545]])
    calc = calculator(official, [8,1,1])
    context = NNAnalyticResponse(calc, xyz)
    rng = np.random.default_rng(193)
    dx = rng.normal(size=xyz.shape) * .1
    dp = {k:rng.normal(size=v.shape)*.03 for k,v in context.shifts.items()}
    step = 2e-4
    def adjoints(x, shifts):
        with patch.object(official, 'matrix_parameter_shifts', return_value=shifts):
            _, result, _ = calc._nn_parameter_response_state(x)
        return {k:v/_MATRIX_SHIFT_FACTORS.get(k,1.) for k,v in result.items()}
    if block == 'geometry':
        actual = context.head_response(coordinate_direction=dx)
        upper = adjoints(xyz+step*dx/ANGSTROM_TO_BOHR, context.shifts)
        lower = adjoints(xyz-step*dx/ANGSTROM_TO_BOHR, context.shifts)
    else:
        actual = context.head_response(parameter_direction=dp)
        upper = adjoints(xyz, type(context.shifts)({k:v+step*dp[k] for k,v in context.shifts.items()}))
        lower = adjoints(xyz, type(context.shifts)({k:v-step*dp[k] for k,v in context.shifts.items()}))
    errors = {k:float(np.max(np.abs(actual[k]-(upper[k]-lower[k])/(2*step)))) for k in context.shifts}
    assert max(errors.values()) < 2e-6, errors


@pytest.mark.parametrize('index', range(6))
def test_official_electronic_reference(official, index):
    path = Path(official.encoder.path).parent/'electronic-reference.json'
    if not path.exists():
        pytest.skip('independent electronic reference fixtures not supplied')
    cases = {entry['index']:entry for entry in json.loads(path.read_text())}
    if index not in cases:
        pytest.skip('reference case not yet supplied')
    case = cases[index]
    calc = calculator(official, case['atomic_numbers'], case['charge'])
    xyz = np.asarray(case['xyz_angstrom'])
    result = calc.evaluate(xyz, compute_bond_orders=False)
    np.testing.assert_allclose(result.energy_hartree, case['energy_hartree'], atol=2e-7, rtol=0)
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, case['gradient_hartree_per_bohr'], atol=2e-6, rtol=0)
    original = GFN2Calculator._single_point
    def same_geometry(worker, positions, *args, **kwargs):
        np.testing.assert_array_equal(positions, xyz * ANGSTROM_TO_BOHR)
        return original(worker, positions, *args, **kwargs)
    with patch.object(GFN2Calculator, '_single_point', new=same_geometry), patch.object(
        GFN2Calculator, 'evaluate_nn_derivatives_development', side_effect=AssertionError('numerical fallback'),
    ), patch.object(GFN2Calculator, 'evaluate_nn_hessian_mixed_response_audit', side_effect=AssertionError('displaced SCC')):
        hessian = calc.evaluate_nn_hessian_analytic(xyz)
    np.testing.assert_allclose(hessian.hessian_hartree_per_bohr2, case['hessian_hartree_per_bohr2'], atol=5e-6, rtol=0)
    assert hessian.translational_residual_hartree_per_bohr2 < 2e-8
    assert hessian.maximum_cpscf_residual < 2e-9
    report = {
        'index': index, 'atomic_numbers': case['atomic_numbers'], 'charge':case['charge'],
        'energy_error_hartree': float(abs(result.energy_hartree-case['energy_hartree'])),
        'gradient_max_error_hartree_per_bohr': float(np.max(np.abs(result.gradient_hartree_per_bohr-case['gradient_hartree_per_bohr']))),
        'hessian_max_error_hartree_per_bohr2': float(np.max(np.abs(hessian.hessian_hartree_per_bohr2-case['hessian_hartree_per_bohr2']))),
        'reciprocity_error':hessian.reciprocity_error_hartree_per_bohr2,
        'translation_residual':hessian.translational_residual_hartree_per_bohr2,
        'cpscf_residual':hessian.maximum_cpscf_residual,
        'passed': True,
    }
    print(report, flush=True)
    destination = os.environ.get('MATRIX_OFFICIAL_NNXTB_REPORT')
    if destination:
        path = Path(destination)
        entries = json.loads(path.read_text()) if path.exists() else {}
        entries[str(index)] = report
        path.write_text(json.dumps(entries, indent=2)+'\n')
