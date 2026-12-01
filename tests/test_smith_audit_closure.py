"""General numerical and gauge checks for the integration-audit corrections."""
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_smith.bmatrix import SparseBMatrix, SparseBRow
from matrix_smith.minimum_domain_conditioning import (
    _SampleRows, _hierarchical_support_id_sets,
)


def sparse(rows):
    return SparseBMatrix(tuple(SparseBRow(len(row), tuple(
        (i, float(x)) for i, x in enumerate(row) if x != 0
    )) for row in rows), column_count=len(rows[0]))


@pytest.mark.parametrize('rotation_seed', [None, 17, 221])
def test_numerical_prefix_prunes_structurally_full_rank_dependency_before_budget(rotation_seed):
    rotation = np.eye(3) if rotation_seed is None else np.linalg.qr(
        np.random.default_rng(rotation_seed).normal(size=(3, 3)))[0]
    fixed = np.array([[1., 0., 0.]]) @ rotation
    # P1 and P2 admit a structural matching, but are physically dependent.
    pool = np.array([[0., 1., 1.], [0., 2., 2.], [0., 1., -1.]]) @ rotation
    samples = (_SampleRows('reference', sparse(fixed), sparse(pool)),)
    args = dict(target_count=2, cache=samples, required_slots=(0,),
                primitive_index={'P1':0, 'P2':1, 'P3':2}, branch_budget=1)
    selected = _hierarchical_support_id_sets(
        (('P1',), ('P2',), ('P3',)), fixed_slots=(0,), **args)
    assert selected == (('P1', 'P3'),)
    rows = np.vstack((fixed, pool[[0, 2]]))
    assert np.linalg.matrix_rank(rows) == 3


def test_prefix_must_be_numerically_valid_in_every_prescribed_sample():
    fixed = sparse([[1., 0., 0.]])
    samples = (
        _SampleRows('reference', fixed, sparse([[0.,1.,1.], [0.,1.,-1.], [0.,2.,-1.]])),
        _SampleRows('displaced', fixed, sparse([[0.,1.,1.], [0.,2.,2.], [0.,1.,-1.]])),
    )
    result = _hierarchical_support_id_sets(
        (('P1',), ('P2',), ('P3',)), target_count=2, cache=samples,
        required_slots=(0,), primitive_index={'P1':0, 'P2':1, 'P3':2},
        fixed_slots=(0,), branch_budget=1)
    assert result == (('P1', 'P3'),)


@pytest.mark.parametrize('xyz', [(0.,0.,-1.), (.3,.2,-.7), (.3,-.2,.7), (-.3,.2,-.7)])
def test_ring_hemisphere_values_and_signed_definitions_use_the_same_gauge(monkeypatch, xyz):
    import matrix_smith.chart_freezing as chart
    ring = tuple(range(1, 7))
    primitives = tuple(SimpleNamespace(identifier=f'P{i}', function='H') for i in range(3))
    gics = tuple(SimpleNamespace(identifier=f'G{i}', name=f'Q{i}', family='RING_PUCKER_COMPONENT',
                                coefficients=((f'P{i}',1.),)) for i in range(3))
    definition = SimpleNamespace(primitives=primitives, gics=gics)
    monkeypatch.setattr(chart, '_selected_gic_values', lambda *a, **k: dict(zip(('G0','G1','G2'), xyz)))
    monkeypatch.setattr(chart, '_ring_pucker_source_ring_keys_for_gic', lambda *a: (ring,))
    phases = chart._ring_puckering_phase_coordinates(definition, atom_symbols=('C',)*6)
    environment = dict(zip(('Q0','Q1','Q2'), xyz), ATAN2=np.arctan2, SQRT=np.sqrt)
    if np.hypot(*xyz[:2]) == 0:
        assert phases[0].reference_value_radian == 0.
        assert phases[0].reference_value_status == 'GAUGE_FIXED_ZERO_RADIAL_AMPLITUDE'
        assert phases[1].reference_value_status == 'DEFINED_CLAMPED_TO_ZERO'
    else:
        for phase in phases:
            evaluated = eval(phase.coordinate_definition.replace('^','**'), {'__builtins__':{}}, environment)
            assert phase.reference_value_radian == pytest.approx(evaluated, abs=1.e-12)
    assert 0 <= phases[1].reference_value_radian <= np.pi/2


@pytest.mark.parametrize('module', ['chart_freezing', 'audits.transition_state',
                                  'transition_state_conditioning', 'definition'])
def test_smith_services_import_in_a_fresh_python_process(module):
    import os
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment['PYTHONPATH'] = os.pathsep.join(
        str(p) for p in (root/'packages').glob('*/src'))
    result = subprocess.run([sys.executable, '-c',
                             f'import matrix_smith.{module}'], env=environment,
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
