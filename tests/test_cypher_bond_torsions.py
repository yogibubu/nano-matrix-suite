"""Regression cases for torsion annotation and symmetry-aware deduplication."""

import networkx as nx
import numpy as np
import pytest

from matrix_cypher.bond_torsions import bonded_paths, classify_bond_torsions, measure_torsions
from matrix_cypher.mouse_ensemble import MouseDuplicateThresholds, deduplicate_mouse_endpoints

NUMBERS = (17, 6, 6, 17)
PATH = (0, 1, 2, 3)


def geometry(angle):
    radians = np.radians(angle)
    return np.array([[0, 1, 0], [0, 0, 0], [1.4, 0, 0],
                     [1.4, np.cos(radians), np.sin(radians)]])


def orders(central):
    matrix = np.zeros((4, 4))
    for i, j, value in ((0, 1, 1.0), (1, 2, central), (2, 3, 1.0)):
        matrix[i, j] = matrix[j, i] = value
    return matrix


@pytest.mark.parametrize('angle, order, label, orthogonal', [
    (0, 1.85, 'cis_candidate', False),
    (180, 1.85, 'trans_candidate', False),
    (-90, 1.85, 'multiple_bond_review', True),
    (60, 1.14, 'single_bond', False),
    (90, 1.14, 'single_bond', True),
    (120, 1.40, 'bond_order_review', False),
])
def test_central_order_and_angle_classification(angle, order, label, orthogonal):
    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, dict(enumerate(NUMBERS)), 'atom')
    angles = measure_torsions(bonded_paths(graph), geometry(angle))
    result = classify_bond_torsions(graph, angles, orders(order))[PATH]
    assert result.angle_deg == pytest.approx(angle)
    assert result.classification == label
    assert result.near_orthogonal is orthogonal


def test_equivalent_substituents_and_collinear_path():
    graph = nx.path_graph(4)
    graph.add_edge(4, 1)
    nx.set_node_attributes(graph, dict(enumerate((*NUMBERS, 17))), 'atom')
    coordinates = np.vstack([geometry(0), [0, -1, 0]])
    result = classify_bond_torsions(graph, measure_torsions(bonded_paths(graph), coordinates),
                                    np.pad(orders(1.85), (0, 1)))
    assert result[PATH].classification == 'equivalent_substituents'
    coordinates[0] = [-1, 0, 0]
    assert measure_torsions(bonded_paths(graph), coordinates)[PATH] is None


def test_duplicate_comparison_under_mapped_reversal_and_periodic_boundary():
    def record(label, angle, perm=(0, 1, 2, 3)):
        return dict(id=label, state='same', energy_hartree=-1.0,
                    coordinates_angstrom=geometry(angle)[list(perm)],
                    atomic_numbers=NUMBERS, edges=[(0, 1), (1, 2), (2, 3)],
                    charges_electron=np.zeros(4), bond_orders=orders(1.85),
                    synthon_descriptors=np.zeros((4, 4)))

    rows = [record('a', 179), record('b', -179, (3, 2, 1, 0)), record('c', 90)]
    report = deduplicate_mouse_endpoints(
        rows, thresholds=MouseDuplicateThresholds(rmsd_angstrom=2, max_displacement_angstrom=2),
        report_torsions=True,
    )
    assert report['duplicate_map'] == {'a': 'a', 'b': 'a', 'c': 'c'}
    assert report['evidence']['b']['torsion_delta_deg'] == pytest.approx(2)
    assert report['bond_torsions']['c'][0]['near_orthogonal']
