from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import matrix_link.optimizer as optimizer


@pytest.mark.parametrize('choice,builder,source', [
    ('berny', '_berny_geometric_fragment_hessian', 'berny-explicit-initial-hessian'),
    ('almloef', '_fischer_almloef_hessian', 'fischer-almloef-explicit-oracle-atlas-source'),
])
def test_explicit_model_reaches_its_builder(choice, builder, source):
    model = SimpleNamespace(simple_chart_runtime=None, kind='sonic', labels=('q1', 'q2'))
    matrix = np.diag([1.0, 2.0])
    with patch.object(optimizer, builder, return_value=matrix) as selected:
        result, provenance = optimizer._initial_optimizer_hessian_selection(
            model, optimizer.OptimizerSettings(initial_hessian_model=choice),
            initial_hessian=None, atoms=('H', 'H'),
            coordinates_angstrom=np.zeros((2, 3)), xyzin_path='unused.xyzin',
        )
    selected.assert_called_once()
    np.testing.assert_array_equal(result, matrix)
    assert provenance == source


def test_caller_hessian_remains_authoritative():
    model = SimpleNamespace(labels=('q1', 'q2'))
    matrix = np.diag([1.0, 2.0])
    result, source = optimizer._initial_optimizer_hessian_selection(
        model, optimizer.OptimizerSettings(initial_hessian_model='berny'),
        initial_hessian=matrix,
    )
    np.testing.assert_array_equal(result, matrix)
    assert source == 'caller-provided-initial-hessian'


def test_soop_uses_covalent_primitive_congruence():
    from matrix_smith import oracle_contract_consumer, evaluation
    import matrix_smith

    soop = SimpleNamespace(function='SOOP')
    stretch = SimpleNamespace(function='R', atoms=(1, 2))
    bend = SimpleNamespace(function='A', atoms=(1, 2, 3))
    noncovalent = SimpleNamespace(function='R', atoms=(1, 3))
    definition = SimpleNamespace(primitives=(soop,), fragment_mode='PSEUDO_BONDS')
    pool = SimpleNamespace(candidates=(stretch, bend, noncovalent),
        contract=SimpleNamespace(primary_topology=SimpleNamespace(bonds=((1, 2), (2, 3)))))
    model = SimpleNamespace(labels=('q1', 'q2'))
    directions = np.eye(2, 9) * optimizer.ANGSTROM_TO_BOHR
    compiled = (np.zeros(2), np.ones(2), np.array([0, 1]), np.array([0, 1, 2]))
    def curvature(primitive, *args):
        assert primitive.function != 'SOOP'
        return 2.0 if primitive.function == 'R' else 3.0
    with patch.object(matrix_smith, 'read_gic_definition_from_xyzin', return_value=definition), \
         patch.object(oracle_contract_consumer, 'load_validated_oracle_candidate_pool', return_value=pool), \
         patch.object(evaluation, 'compiled_gic_primitive_csr', return_value=compiled) as compile_rows, \
         patch.object(optimizer, '_optimizer_directions_at_geometry', return_value=directions), \
         patch.object(optimizer, '_gaussian_gredfc_primitive_curvature', side_effect=curvature):
        hessian = optimizer._gaussian_berny_pseudobond_hessian(
            model, ('C', 'C', 'C'), np.zeros((3, 3)), xyzin_path='unused.xyzin')
    assert compile_rows.call_args.args[0] == (stretch, bend)
    np.testing.assert_allclose(hessian, np.diag([2.0, 3.0]))
