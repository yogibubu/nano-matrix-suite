import numpy as np

from matrix_geomlearn.higher_order import augment_record, wrap_radians
from matrix_geomlearn.data import angle_degrees
from matrix_geomlearn.model import SynthonGeometryNetwork, collate
from matrix_geomlearn.postprocess import realize_internal_coordinates
from matrix_chem.primitive_coordinates import dihedral


def _chain_record():
    xyz = np.array([[0., 0., 0.], [1.5, 0., 0.], [2.0, 1.4, 0.], [3.4, 1.5, 0.8]])
    bonds = np.array([[0, 1], [1, 2], [2, 3]])
    angles = np.array([[0, 1, 2], [1, 2, 3]])
    lengths = np.linalg.norm(xyz[bonds[:, 0]] - xyz[bonds[:, 1]], axis=1).astype(np.float32)
    degrees = np.array([angle_degrees(xyz, *ijk) for ijk in angles], dtype=np.float32)
    return {
        "symbols": ["C"] * 4, "coordinates": xyz,
        "node": np.zeros((4, 20), dtype=np.float32),
        "edge_index": np.array([[a, b] for i, j in bonds for a, b in ((i, j), (j, i))]),
        "edge_features": np.zeros((6, 6), dtype=np.float32),
        "bonds": bonds, "bond_source": lengths,
        "bond_target": lengths.copy(),
        "bond_order": np.ones(3, dtype=np.float32),
        "angles": angles,
        "angle_source": degrees,
        "angle_target": degrees.copy(),
        "angle_adjacent": np.zeros((2, 4), dtype=np.float32),
    }


def test_higher_order_features_distinguish_12_13_14():
    record = augment_record(_chain_record())
    edges = {tuple(pair): features for pair, features in zip(record["edge_index"], record["edge_features"])}
    assert edges[(0, 1)][6:].tolist() == [1., 0., 0.]
    assert edges[(0, 2)][6:].tolist() == [0., 1., 0.]
    assert edges[(0, 3)][6:].tolist() == [0., 0., 1.]
    assert record["torsions"].tolist() == [[0, 1, 2, 3]]


def test_higher_order_network_has_periodic_torsion_readout():
    record = augment_record(_chain_record())
    model = SynthonGeometryNetwork(20, width=16, depth=1, edge_size=8, torsion_readout=True)
    output = model(collate([record]))
    assert len(output) == 3
    assert [len(value) for value in output] == [3, 2, 1]
    assert abs(float(output[2][0].detach())) < 1e-9
    assert np.isclose(wrap_radians(np.pi + 0.1), -np.pi + 0.1)


def test_torsion_aware_realization_preserves_target():
    record = augment_record(_chain_record())
    source = record["coordinates"]
    corrected, diagnostics = realize_internal_coordinates(
        source, record["bonds"], record["bond_source"],
        record["angles"], record["angle_source"],
        torsions=record["torsions"], torsion_radians=record["torsion_source"],
    )
    assert diagnostics["solver_success"]
    assert diagnostics["torsion_target_count"] == 1
    assert np.max(np.abs(corrected - source)) < 0.01


def test_torsion_aware_realization_changes_phase_without_bond_damage():
    record = augment_record(_chain_record())
    source = record["coordinates"]
    target = record["torsion_source"] + 0.10
    corrected, diagnostics = realize_internal_coordinates(
        source, record["bonds"], record["bond_source"],
        record["angles"], record["angle_source"],
        torsions=record["torsions"], torsion_radians=target,
    )
    phase = dihedral(*record["torsions"][0], corrected)
    assert diagnostics["solver_success"]
    assert abs(wrap_radians(phase - target[0])) < 0.01
    assert diagnostics["max_bond_target_deviation_A"] < 0.002
