"""Frozen molecular and interface regressions; no electronic calculations."""
from dataclasses import replace
from pathlib import Path
import csv
import numpy as np
import pytest
from matrix_chem import kabsch_align
from matrix_morpheus import (
    IsotopologueObservation, RotationalConstants, SemiexperimentalFitRequest,
    fit_semiexperimental_geometry, initial_geometry_predicates,
    read_geometry_input, read_observations, read_semiexperimental_job,
)
from matrix_morpheus.fit_outputs import _uncertainty_diagnostic_rows
from matrix_morpheus.measurement_model import _constants_vector, _covariance

FIXTURE = Path(__file__).parent / 'fixtures/morpheus/camphor'

@pytest.fixture(scope='module')
def camphor_runs(tmp_path_factory):
    job = read_semiexperimental_job(FIXTURE / 'camphor.mse.toml')
    observations = read_observations(job.observations)
    assert len(observations) == 12 and len(job.qm_predicates) == 178
    runs = {}
    for coordinates in ('gic', 'cartesian_symmetry'):
        for normalization in ('absolute', 'residual_scaled'):
            request = SemiexperimentalFitRequest(
                initial_geometry=FIXTURE / 'initial.xyz', observations=observations,
                observable='moments', rotational_components='ABC',
                coordinate_model=coordinates, qm_predicates=job.qm_predicates,
                rigid_fragments=False, uncertainty_model=normalization,
            )
            runs[coordinates, normalization] = fit_semiexperimental_geometry(
                request, max_iter=100,
                outdir=tmp_path_factory.mktemp(f'camphor_{coordinates}_{normalization}'),
            )
    return runs

@pytest.mark.parametrize('coordinates', ['gic', 'cartesian_symmetry'])
@pytest.mark.parametrize('normalization', ['absolute', 'residual_scaled'])
def test_camphor_reproduces_frozen_structure_and_rotational_residual(camphor_runs, coordinates, normalization):
    fit = camphor_runs[coordinates, normalization]
    reference = read_geometry_input(FIXTURE / 'archived_equilibrium.xyz')
    delta = kabsch_align(fit.final_coordinates_angstrom, reference.coordinates_angstrom) - reference.coordinates_angstrom
    assert np.max(np.linalg.norm(delta, axis=1)) < 5e-7
    rms = np.sqrt(np.mean([r.difference_MHz ** 2 for r in fit.rotational_constants]))
    assert rms == pytest.approx(0.07881264807953468, abs=1e-7)
    assert fit.diagnostics.rank == fit.diagnostics.n_optimized_parameters == 75
    assert fit.diagnostics.convergence_reason in {'gradient_tolerance', 'rms_tolerance', 'objective_tolerance', 'step_tolerance'}

@pytest.mark.parametrize('normalization', ['absolute', 'residual_scaled'])
def test_camphor_coordinate_representations_agree(camphor_runs, normalization):
    internal = camphor_runs['gic', normalization]
    cartesian = camphor_runs['cartesian_symmetry', normalization]
    delta = kabsch_align(internal.final_coordinates_angstrom, cartesian.final_coordinates_angstrom) - cartesian.final_coordinates_angstrom
    assert np.max(np.linalg.norm(delta, axis=1)) < 5e-7
    first = {r.label: r for r in internal.geometry_parameters if r.kind == 'bond'}
    second = {r.label: r for r in cartesian.geometry_parameters if r.kind == 'bond'}
    for label, row in first.items():
        assert row.sigma_angstrom == pytest.approx(second[label].sigma_angstrom, rel=1e-5)

@pytest.mark.parametrize('coordinates', ['gic', 'cartesian_symmetry'])
def test_camphor_uncertainty_mode_changes_errors_not_geometry(camphor_runs, coordinates):
    absolute = camphor_runs[coordinates, 'absolute']
    scaled = camphor_runs[coordinates, 'residual_scaled']
    np.testing.assert_allclose(absolute.final_coordinates_angstrom, scaled.final_coordinates_angstrom, atol=1e-12)
    np.testing.assert_allclose(scaled.covariance, absolute.covariance * scaled.diagnostics.reduced_chi_square, rtol=1e-10, atol=1e-15)

@pytest.mark.parametrize('rescale', [False, True])
def test_covariance_and_uncertainty_diagnostics_have_one_normalization(rescale):
    jac = np.asarray([[1., 2.], [3., -1.], [2., 1.], [4., 2.]])
    residual = np.asarray([.4, -.2, .3, .7])
    covariance = _covariance(jac, residual, scale_by_residual=rescale)
    rows = _uncertainty_diagnostic_rows(('q1', 'q2'), jac, residual, scale_by_residual=rescale)
    errors = np.asarray([r[4] for r in rows if r[0] == 'default'])
    np.testing.assert_allclose(errors, np.sqrt(np.diag(covariance)), rtol=1e-12)

def test_job_keeps_legacy_defaults_and_rejects_quoted_fragment_boolean(tmp_path):
    text = (FIXTURE / 'camphor.mse.toml').read_text()
    text = text.replace('geometry = "initial.xyz"', f'geometry = "{FIXTURE / "initial.xyz"}"')
    text = text.replace('observations = "observations.csv"', f'observations = "{FIXTURE / "observations.csv"}"')
    path = tmp_path / 'job.mse.toml'
    path.write_text(text.replace('rigid_fragments = false\n', '').replace('uncertainty_model = "residual_scaled"\n', ''))
    job = read_semiexperimental_job(path)
    assert job.rigid_fragments is True and job.uncertainty_model == 'absolute'
    path.write_text(text.replace('rigid_fragments = false', 'rigid_fragments = "false"'))
    with pytest.raises(ValueError, match='rigid_fragments must be a boolean'):
        read_semiexperimental_job(path)

@pytest.mark.parametrize('coordinates', ['gic', 'cartesian_symmetry'])
@pytest.mark.parametrize('rigid', [False, True])
def test_fragment_geometry_is_fixed_only_by_selected_policy(tmp_path, coordinates, rigid):
    atoms = ('O', 'H', 'H', 'O', 'H', 'H')
    xyz = np.asarray([[0., 0., 0.], [.96, 0., 0.], [-.24, .93, 0.], [2.85, .1, .02], [3.22, .9, .3], [3.5, -.6, -.1]])
    path = tmp_path / 'water_dimer.xyz'
    path.write_text('6\nnonplanar water dimer\n' + ''.join(f'{a} {x:.10f} {y:.10f} {z:.10f}\n' for a, (x, y, z) in zip(atoms, xyz)))
    observations = tuple(IsotopologueObservation(label=label, constants=RotationalConstants(1., 1., 1.), substitutions=subs)
                         for label, subs in [('parent', {}), ('18O1', {1: 18}), ('18O2', {4: 18}), ('D2', {2: 2})])
    values = _constants_vector(atoms, xyz, observations).reshape(-1, 3)
    observations = tuple(replace(obs, constants=RotationalConstants(*map(float, row))) for obs, row in zip(observations, values))
    predicates = initial_geometry_predicates(atoms, xyz, distance_sigma_angstrom=.003, angle_sigma_degree=.3,
                                            dihedral_sigma_degree=.5, scope=('bonds', 'angles'))
    result = fit_semiexperimental_geometry(SemiexperimentalFitRequest(
        initial_geometry=path, observations=observations, coordinate_model=coordinates,
        observable='rotational_constants', rotational_components='ABC', qm_predicates=predicates, rigid_fragments=rigid,
    ), max_iter=2, outdir=tmp_path / 'fit')
    constraints = list(csv.DictReader((tmp_path / 'fit/semiexp_constraints.csv').open()))
    fixed = [r for r in constraints if r['kind'] == 'expanded_primitive']
    if rigid:
        assert fixed and result.diagnostics.n_optimized_parameters == 6
    else:
        assert fixed == [] and result.diagnostics.n_optimized_parameters == 12

def test_cartesian_geometry_comparison_removes_rigid_frame():
    from matrix_morpheus.validation import _geometry_delta
    xyz = np.asarray([[0., 0., 0.], [1., 0., 0.], [.2, .9, .3]])
    rotation = np.asarray([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    rms, maximum = _geometry_delta(xyz @ rotation + np.asarray([4., -2., 3.]), xyz)
    assert rms < 1e-12 and maximum < 1e-12
