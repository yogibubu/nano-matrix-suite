from dataclasses import replace

import numpy as np
import pytest

from matrix_rovib.adaptive_couplings import (
    NModeCouplingBlock, apply_physical_field_blocks, select_nmode_couplings,
)
from tests.test_matrix_lock_adaptive_couplings import problem


def intensity_problem():
    surface, spec, blocks, request = problem()
    for i, observation in enumerate(request['observations']):
        observation['upper']['reference_index'] = i
    return surface, spec, blocks, request


def test_dipole_only_block_is_selected_by_intensity_budget():
    surface, spec, blocks, request = intensity_problem()
    dipole = np.zeros(surface.grid_shape+(3,))
    dipole[..., 0] = 1.
    surface = replace(surface, dipole_au=dipole)
    blocks = [blocks[1], NModeCouplingBlock('dipole', field_increments={'dipole_au': dipole})]
    # Frequencies alone cannot see the property increment.
    spectral = select_nmode_couplings(surface, request, spec, blocks, frequency_budget_MHz=1.)
    assert spectral.report['selected_blocks'] == []
    joint = select_nmode_couplings(surface, request, spec, blocks, frequency_budget_MHz=1.,
                                  observable_budgets={'intensity': 1e-7})
    assert joint.report['qualified']
    assert joint.report['selected_blocks'] == ['dipole']
    assert joint.report['observable_comparisons']['intensity']['budget'] == [1e-7]*3
    assert not joint.report['property_basis_convergence_certified']


def test_joint_quadratic_increment_reconstructs_cross_correlated_rho_and_R():
    surface, _, _, _ = problem()
    d = surface.dimension
    delta = np.zeros(surface.grid_shape+(d+3, d+3))
    delta[..., 0, 0] = 1000.
    delta[..., 0, d] = delta[..., d, 0] = -40.
    delta[..., d, d] = 2.
    result = apply_physical_field_blocks(surface, [NModeCouplingBlock('kinetics',
        field_increments={'quadratic_kinetic_MHz': delta})])
    assert result.F_MHz[..., 0, 0] == pytest.approx(51000.)
    assert result.rho[..., 0, 0] == pytest.approx(40./51000.)
    assert result.R_MHz[..., 0, 0] == pytest.approx(1002.-1600./51000.)
    # Applying two constituents together must not test an unphysical partial sum.
    negative = -2*delta
    a = NModeCouplingBlock('a', field_increments={'quadratic_kinetic_MHz': negative})
    b = NModeCouplingBlock('b', field_increments={'quadratic_kinetic_MHz': 3*delta})
    together = apply_physical_field_blocks(surface, [a, b])
    assert together.rho == pytest.approx(result.rho)
    assert together.R_MHz == pytest.approx(result.R_MHz)


def test_atomic_pes_metric_and_property_block_preserves_prerequisites():
    surface, spec, _, request = intensity_problem()
    dipole = np.ones(surface.grid_shape+(3,))
    surface = replace(surface, dipole_au=dipole)
    prerequisite = NModeCouplingBlock('frame', field_increments={'potential_MHz': np.zeros(surface.grid_shape)})
    increment = NModeCouplingBlock('physical-orbit', prerequisites=('frame',), field_increments={
        'potential_MHz': np.ones(surface.grid_shape), 'dipole_au': dipole,
        'geometric_potential_MHz': np.full(surface.grid_shape, 2.)})
    result = select_nmode_couplings(surface, request, spec, [increment, prerequisite],
        frequency_budget_MHz=1., observable_budgets={'intensity': 1e-8})
    assert result.report['qualified']
    assert result.report['selected_blocks'] == ['frame', 'physical-orbit']
    assert result.surface.geometric_potential_MHz == pytest.approx(2.)


def test_physical_increment_rejects_bad_forms_and_wrong_frame_dimensions():
    surface, _, _, _ = problem()
    d = surface.dimension
    bad = np.zeros(surface.grid_shape+(d+3, d+3))
    bad[..., 0, 0] = -1e9
    with pytest.raises(ValueError, match='positive definite'):
        apply_physical_field_blocks(surface, [NModeCouplingBlock('bad', field_increments={'quadratic_kinetic_MHz': bad})])
    for name, value in [('F_MHz', np.zeros(1)), ('dipole_au', np.zeros(1)),
                        ('potential_MHz', np.full(surface.grid_shape, np.nan))]:
        with pytest.raises(ValueError):
            apply_physical_field_blocks(surface, [NModeCouplingBlock('bad', field_increments={name: value})])


def test_joint_hierarchy_honours_evaluation_limit():
    surface, spec, _, request = intensity_problem()
    dipole = np.ones(surface.grid_shape+(3,))
    surface = replace(surface, dipole_au=dipole)
    blocks = [NModeCouplingBlock('dipole', field_increments={'dipole_au': dipole}),
              NModeCouplingBlock('other', field_increments={'potential_MHz': np.zeros(surface.grid_shape)})]
    result = select_nmode_couplings(surface, request, spec, blocks, frequency_budget_MHz=1.,
        observable_budgets={'intensity': 1e-8}, maximum_evaluations=2)
    assert not result.report['qualified']
    assert result.report['evaluation_count'] == 2
