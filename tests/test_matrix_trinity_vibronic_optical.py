"""Analytic optical limits, independent sums and symmetry/response tests."""
import json
import numpy as np
import pytest
from matrix_trinity import (harmonic_operator_spectrum, harmonic_circular_spectrum,
    harmonic_two_photon_spectrum, harmonic_mcd_spectrum, harmonic_mcd_manifold_spectrum, run_esalc_optical_workflow)
from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS
from matrix_trinity.vibronic_optical import _orientations
from tests.test_matrix_trinity_vibronic_raman import oscillator
from tests.test_matrix_trinity_vibronic_harmonic import two_mode_model, workflow_request


def test_bank_ti_td_complex_interference_matches_independent_dipoles():
    from matrix_trinity.vibronic_raman import _dipoles
    from matrix_trinity.vibronic_ti import _occupation_array
    m = two_mode_model(); c = m.transition_dipole_au; h = m.transition_gradient_dimensionless_au
    w = np.array([np.eye(3), [[0, -.5j, 0], [.5j, 0, 0], [0, 0, 0]]])
    ti = harmonic_operator_spectrum(m, c, w, gradients=h, maximum_final_quanta=24, maximum_class=2, workers=1)
    td = harmonic_operator_spectrum(m, c, w, gradients=h, method='TD', time_points=257,
                                    time_step_fs=.3, gaussian_sigma_cm=100, workers=2)
    states = _occupation_array(2, 24, 2, 10000, 1)
    dipoles, _ = _dipoles(m, np.zeros((1, 2), int), states, 500000, 1)
    strength = np.einsum('ta,jab,tb->jt', dipoles[0], w, dipoles[0].conj()).real
    times = td['times_fs']
    exact = strength @ np.exp(-1j*(m.origin_cm+states @ m.final_frequencies_cm)[:, None]*PHASE_PER_CM_FS*times)
    np.testing.assert_allclose(td['correlations'], exact, atol=2e-10, rtol=2e-9)
    np.testing.assert_allclose(ti['strengths'].sum(axis=1), td['sum_rules'], atol=2e-10)
    assert not td['diagnostics']['finite_state_sum_used']
    assert td['diagnostics']['estimated_parallel_workspace_bytes'] <= 256*1024**2


def test_finite_temperature_bank_and_emission_against_existing_engine():
    from matrix_trinity import harmonic_vibronic_ti, harmonic_vibronic_td
    m = two_mode_model()
    for kind in ('absorption', 'emission'):
        controls = dict(kind=kind, temperature_K=350., workers=1)
        td = harmonic_operator_spectrum(m, m.transition_dipole_au, [np.eye(3)],
            gradients=m.transition_gradient_dimensionless_au, method='TD', time_points=129, **controls)
        old = harmonic_vibronic_td(m, time_points=129, **controls)
        np.testing.assert_allclose(td['correlations'][0], old['correlation'], rtol=1e-11, atol=1e-11)
        ti = harmonic_operator_spectrum(m, m.transition_dipole_au, [np.eye(3)],
            gradients=m.transition_gradient_dimensionless_au, maximum_final_quanta=8, **controls)
        old = harmonic_vibronic_ti(m, maximum_final_quanta=8, **controls)
        np.testing.assert_allclose(ti['strengths'].sum(), old['diagnostics']['computed_strength_au2'], atol=1e-11)


def test_ecd_cpl_phase_and_physical_dissymmetry():
    m = oscillator(.4)
    e = np.array([1., .2j, .3]); magnetic = 1j*.02*e
    for name in ('ECD', 'CPL'):
        r = harmonic_circular_spectrum(m, e, magnetic, spectroscopy=name, maximum_final_quanta=12)
        phase = np.exp(.7j)
        phased = harmonic_circular_spectrum(m, e*phase, magnetic*phase, spectroscopy=name, maximum_final_quanta=12)
        np.testing.assert_allclose(phased['strengths'], r['strengths'], atol=1e-14)
        assert np.all(abs(r['dissymmetry'][r['dissymmetry_valid']]) <= 2+1e-12)
        sign = -1 if name == 'ECD' else 1
        np.testing.assert_allclose(r['sum_rules'][2], sign*.02*np.vdot(e, e).real)
    zero = harmonic_circular_spectrum(m, e, np.zeros(3))
    np.testing.assert_array_equal(zero['strengths'][2], 0)


def test_tpa_matches_existing_gfn2_normalization_and_rotation():
    rng = np.random.default_rng(8)
    tensor = rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)); tensor += tensor.T
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    r = harmonic_two_photon_spectrum(oscillator(), tensor, maximum_final_quanta=0)
    rotated = harmonic_two_photon_spectrum(oscillator(), rotation @ tensor @ rotation.T, maximum_final_quanta=0)
    np.testing.assert_allclose(r['strengths'], rotated['strengths'], atol=1e-13)
    expected = (abs(np.trace(tensor))**2+2*np.sum(abs(tensor)**2))/15
    np.testing.assert_allclose(r['strengths'][0, 0], expected, rtol=2e-14)
    circular = (3*np.sum(abs(tensor)**2)-abs(np.trace(tensor))**2)/15
    np.testing.assert_allclose(r['strengths'][1:, 0], circular, rtol=2e-14)


def test_tpcd_magnetic_and_quadrupole_interference_and_reflection():
    rng = np.random.default_rng(9)
    s = rng.normal(size=(3, 3)); s += s.T
    u = 1j*.01*rng.normal(size=(3, 3))
    q = rng.normal(size=(3, 3, 3)); q += q.swapaxes(1, 2)
    q -= np.einsum('i,jk->ijk', np.trace(q, axis1=1, axis2=2)/3, np.eye(3))
    kw = dict(spectroscopy='TPCD', photon_wavenumber_cm=10000., gauge='length', tensor_origin_bohr=[0, 0, 0], maximum_final_quanta=0)
    r = harmonic_two_photon_spectrum(oscillator(), s, magnetic_tensor_over_c=u, quadrupole_tensor=q, **kw)
    mirrored = harmonic_two_photon_spectrum(oscillator(), s, magnetic_tensor_over_c=-u, quadrupole_tensor=-q, **kw)
    np.testing.assert_allclose(mirrored['strengths'][-1], -r['strengths'][-1], atol=1e-15)
    # The two mechanisms are independently linear, including their cancellation.
    only_m = harmonic_two_photon_spectrum(oscillator(), s, magnetic_tensor_over_c=u, quadrupole_tensor=q*0, **kw)
    only_q = harmonic_two_photon_spectrum(oscillator(), s, magnetic_tensor_over_c=u*0, quadrupole_tensor=q, **kw)
    np.testing.assert_allclose(r['strengths'][-1], only_m['strengths'][-1]+only_q['strengths'][-1], atol=1e-15)
    assert abs(only_m['strengths'][-1, 0]) > 1e-5
    assert abs(only_q['strengths'][-1, 0]) > 1e-7
    with pytest.raises(ValueError, match='common finite origin'):
        harmonic_two_photon_spectrum(oscillator(), s, magnetic_tensor_over_c=u,
            quadrupole_tensor=q, spectroscopy='TPCD', photon_wavenumber_cm=10000, gauge='length')


def test_mcd_abc_against_independent_weak_field_spectrum():
    weights, directions, _, plus, minus = _orientations()
    mu = np.array([1., 1j, .3]); derivative = np.array([[0, 0, .03], [0, 0, -.04j], [.02, .01j, 0]])
    slope = np.array([.2, -.1, .8]); lower = np.array([-.1, .03, -.3]); temperature = 180.
    r = harmonic_mcd_spectrum(oscillator(), mu, derivative, transition_zeeman_cm_per_T=slope,
        lower_zeeman_cm_per_T=lower, temperature_K=temperature, maximum_initial_quanta=8, maximum_final_quanta=8)
    a, b, c = r['strengths'].sum(axis=1)
    from matrix_trinity.vibronic_harmonic import HCK_K_CM
    axis = np.linspace(-250., 250., 103); sigma = 90.
    line = lambda x: np.exp(-.5*(x/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
    def field_spectrum(field):
        dipoles = mu+field*np.einsum('ij,tj->ti', derivative, directions)
        populations = 1-field*HCK_K_CM*(directions @ lower)/temperature
        intensity = (abs(np.einsum('ti,ti->t', plus, dipoles))**2-abs(np.einsum('ti,ti->t', minus, dipoles))**2)
        return np.einsum('t,t,t,tx->x', weights, populations, intensity, line(axis[None, :]-field*(directions @ slope)[:, None]))
    numerical = (field_spectrum(.0001)-field_spectrum(-.0001))/.0002
    expected = -a*axis/sigma**2*line(axis)+(b+c/temperature)*line(axis)
    np.testing.assert_allclose(numerical, expected, atol=2e-13, rtol=2e-7)
    td = harmonic_mcd_spectrum(oscillator(), mu, derivative, transition_zeeman_cm_per_T=slope,
        lower_zeeman_cm_per_T=lower, temperature_K=temperature, method='TD', time_step_fs=2., time_points=4097, gaussian_sigma_cm=sigma)
    x = td['wavenumbers_cm']-20000.
    exact = (-a*x/sigma**2+b+c/temperature)*line(x)
    np.testing.assert_allclose(td['MCD_density_per_T_per_cm'], exact, atol=2e-12, rtol=1e-7)


def test_workflow_native_esalc_and_cli(tmp_path):
    old = workflow_request()
    request = {key: old[key] for key in ('initial', 'final', 'electronic_gap_cm')}
    request.update(schema='matrix.sati.optical_request.v1', spectroscopy='ECD',
        properties=dict(electric_dipole_au=dict(value=[1, 0, 0]),
                        magnetic_dipole_over_c_au=dict(value=dict(real=[0, 0, 0], imag=[.01, 0, 0]))),
        controls=dict(maximum_final_quanta=6))
    result = run_esalc_optical_workflow(request)
    assert result['result']['spectroscopy'] == 'ECD'
    assert result['provenance']['coordinate_owner'] == 'SMITH/ESALC'
    from matrix_cli.cli import main
    from pathlib import Path
    source = tmp_path/'request.json'; destination = tmp_path/'result.json'
    source.write_text(json.dumps(request))
    assert main(['sati', 'optical', str(source), '--out', str(destination)], repo_root=Path.cwd()) == 0
    assert json.loads(destination.read_text())['configuration_sha256'] == result['configuration_sha256']


def test_bank_limits_and_signed_omission_bounds():
    with pytest.raises(MemoryError):
        harmonic_operator_spectrum(oscillator(), [1], [[[1]]], method='TD', memory_budget_bytes=10)
    with pytest.raises(ValueError, match='Hermitian'):
        harmonic_operator_spectrum(oscillator(), [1, 1], [[[0, 1], [0, 0]]])
    short = harmonic_operator_spectrum(oscillator(1.), [1, 1j], [[[0, -.5j], [.5j, 0]]], maximum_final_quanta=0)
    full = harmonic_operator_spectrum(oscillator(1.), [1, 1j], [[[0, -.5j], [.5j, 0]]], maximum_final_quanta=24)
    assert abs(full['strengths'].sum()-short['strengths'].sum()) <= short['diagnostics']['observable_omission_bounds'][0]+1e-14


def test_degenerate_mcd_is_invariant_to_complex_electronic_basis():
    rng = np.random.default_rng(18); ng, ne = 2, 3
    mu = rng.normal(size=(ng, ne, 3))+1j*rng.normal(size=(ng, ne, 3))
    derivative = rng.normal(size=(ng, ne, 3, 3))+1j*rng.normal(size=(ng, ne, 3, 3))
    zl = rng.normal(size=(3, ng, ng))+1j*rng.normal(size=(3, ng, ng)); zl += zl.conj().swapaxes(1, 2)
    zu = rng.normal(size=(3, ne, ne))+1j*rng.normal(size=(3, ne, ne)); zu += zu.conj().swapaxes(1, 2)
    ul = np.linalg.qr(rng.normal(size=(ng, ng))+1j*rng.normal(size=(ng, ng)))[0]
    uu = np.linalg.qr(rng.normal(size=(ne, ne))+1j*rng.normal(size=(ne, ne)))[0]
    def solve(mu, derivative, zl, zu):
        return harmonic_mcd_manifold_spectrum(oscillator(), mu, derivative,
            lower_zeeman_matrices_cm_per_T=zl, upper_zeeman_matrices_cm_per_T=zu,
            maximum_initial_quanta=0, maximum_final_quanta=0)
    old = solve(mu, derivative, zl, zu)
    new = solve(np.einsum('ga,gei,eb->abi', ul, mu, uu.conj()),
                np.einsum('ga,geij,eb->abij', ul, derivative, uu.conj()),
                ul.conj().T @ zl @ ul, uu.conj().T @ zu @ uu)
    np.testing.assert_allclose(new['strengths'], old['strengths'], atol=2e-13, rtol=2e-12)
    assert np.all(abs(old['strengths'][:, 0]) > 1e-4)


def test_tpcd_and_ecd_rotational_covariance_with_ht():
    rng = np.random.default_rng(24)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    mu = rng.normal(size=3)+1j*rng.normal(size=3); mag = rng.normal(size=3)+1j*rng.normal(size=3)
    de = rng.normal(size=(3, 1)); dm = rng.normal(size=(3, 1))
    r = harmonic_circular_spectrum(oscillator(.3), mu, mag, electric_gradient=de, magnetic_gradient=dm)
    rotated = harmonic_circular_spectrum(oscillator(.3), rotation @ mu, rotation @ mag,
                                          electric_gradient=rotation @ de, magnetic_gradient=rotation @ dm)
    np.testing.assert_allclose(r['strengths'], rotated['strengths'], atol=2e-14)
    s = rng.normal(size=(3, 3)); s += s.T
    u = 1j*rng.normal(size=(3, 3))
    q = rng.normal(size=(3, 3, 3)); q += q.swapaxes(1, 2)
    q -= np.einsum('i,jk->ijk', np.trace(q, axis1=1, axis2=2)/3, np.eye(3))
    kw = dict(spectroscopy='TPCD', photon_wavenumber_cm=10000., gauge='length', tensor_origin_bohr=[0, 0, 0])
    a = harmonic_two_photon_spectrum(oscillator(.3), s, magnetic_tensor_over_c=u, quadrupole_tensor=q, **kw)
    b = harmonic_two_photon_spectrum(oscillator(.3), rotation @ s @ rotation.T, magnetic_tensor_over_c=rotation @ u @ rotation.T,
        quadrupole_tensor=np.einsum('ia,jb,kc,abc->ijk', rotation, rotation, rotation, q), **kw)
    np.testing.assert_allclose(a['strengths'], b['strengths'], atol=5e-14)


def test_degenerate_mcd_against_finite_field_electronic_diagonalizations():
    rng = np.random.default_rng(72); ng, ne = 2, 3
    mu = rng.normal(size=(ng, ne, 3))+1j*rng.normal(size=(ng, ne, 3))
    zl = rng.normal(size=(3, ng, ng))+1j*rng.normal(size=(3, ng, ng)); zl += zl.conj().swapaxes(1, 2)
    zu = rng.normal(size=(3, ne, ne))+1j*rng.normal(size=(3, ne, ne)); zu += zu.conj().swapaxes(1, 2)
    response = harmonic_mcd_manifold_spectrum(oscillator(), mu, np.zeros((ng, ne, 3, 3)),
        lower_zeeman_matrices_cm_per_T=zl, upper_zeeman_matrices_cm_per_T=zu,
        maximum_initial_quanta=0, maximum_final_quanta=0, temperature_K=250.)
    weights, directions, _, plus, minus = _orientations()
    from matrix_trinity.vibronic_harmonic import HCK_K_CM
    def intensity(field):
        lower, ul = np.linalg.eigh(field*np.einsum('ta,agh->tgh', directions, zl))
        upper, uu = np.linalg.eigh(field*np.einsum('ta,aef->tef', directions, zu))
        population = np.exp(-HCK_K_CM*lower/250.)
        population /= population.sum(axis=1)[:, None]
        transformed = np.einsum('tga,gei,teb->tabi', ul, mu, uu.conj())
        strengths = abs(np.einsum('ti,tgei->tge', plus, transformed))**2-abs(np.einsum('ti,tgei->tge', minus, transformed))**2
        shifts = upper[:, None, :]-lower[:, :, None]
        profile = np.exp(-.5*((30.-shifts)/90.)**2)/(np.sqrt(2*np.pi)*90.)
        return np.einsum('t,tg,tge,tge->', weights, population, strengths, profile)
    numerical = (intensity(1e-4)-intensity(-1e-4))/2e-4
    a, b, c = response['sum_rules']
    expected = (-a*30./90.**2+b+c/250.)*np.exp(-.5*(30./90.)**2)/(np.sqrt(2*np.pi)*90.)
    np.testing.assert_allclose(numerical, expected, atol=2e-11, rtol=2e-7)


@pytest.mark.parametrize('name', ['ecd', 'cpl', 'mcd', 'tpa', 'tpcd'])
def test_published_example_requests_ti_and_td(name):
    from pathlib import Path
    request = json.loads(Path(f'examples/trinity/optical/{name}.json').read_text())
    ti = run_esalc_optical_workflow(request)['result']
    request['controls'] = dict(method='TD', time_points=257, workers=2)
    td = run_esalc_optical_workflow(request)['result']
    np.testing.assert_allclose(ti['sum_rules'], td['sum_rules'], atol=1e-14)
    assert td['diagnostics']['linear_solve_rhs'] <= td['diagnostics']['active_gaussian_dimension']+1
    assert not td['diagnostics']['finite_state_sum_used']
    assert np.all(np.isfinite(td['densities_per_cm']))
