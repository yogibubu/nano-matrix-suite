"""Regression checks through the frozen ORACLE -> SMITH handoff."""
import numpy as np
import pytest
from ase.build import molecule
from ase.io import write

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section, read_enriched_xyz
from matrix_fragments import write_fragment_build_section
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_oracle.sonic_contract_builder import _fullerene_face_diagonal_specs
from matrix_smith import build_gic_definition_from_oracle_contract
from matrix_smith.oracle_contract_consumer import load_validated_oracle_candidate_pool


@pytest.mark.parametrize("distortion", [0.0, 0.04])
def test_c60_frozen_handoff(tmp_path, distortion):
    source, target = tmp_path / "c60.xyz", tmp_path / "c60.xyzin"
    atoms = molecule("C60")
    atoms.positions += distortion * np.random.default_rng(2026).normal(size=(60, 3))
    write(source, atoms)
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    contract = write_oracle_sonic_contract_from_xyzin(target)
    diagonals = tuple(p for p in contract.primitive_candidates
                      if p.family == "FULLERENE_FACE_DIAGONAL")
    assert len(diagonals) == 240  # 12 pentagons * 5 + 20 hexagons * 9
    assert all(p.owner_id == "PRIMARY_TOPOLOGY" for p in diagonals)
    pool = load_validated_oracle_candidate_pool(target)
    assert {p.candidate_id for p in diagonals} <= {p.identifier for p in pool.candidates}
    definition = build_gic_definition_from_oracle_contract(target)
    assert definition.rank == definition.target_rank == 174
    assert any(p.family == "FULLERENE_FACE_DIAGONAL" for p in definition.primitives)
    from matrix_smith.evaluation import evaluate_gic_values_and_sparse_b_matrix
    xyz = np.asarray(read_enriched_xyz(target).coordinates_angstrom)
    values, b = evaluate_gic_values_and_sparse_b_matrix(definition, coordinates_angstrom=xyz)
    assert np.isfinite(values).all()
    rows = np.asarray([row.to_dense() for row in b.rows])
    assert np.linalg.matrix_rank(rows, tol=1.e-8) == 174
    delta = np.random.default_rng(14).normal(size=xyz.shape)
    plus, _ = evaluate_gic_values_and_sparse_b_matrix(definition, coordinates_angstrom=xyz+1.e-6*delta)
    minus, _ = evaluate_gic_values_and_sparse_b_matrix(definition, coordinates_angstrom=xyz-1.e-6*delta)
    np.testing.assert_allclose((plus-minus)/2.e-6, rows @ delta.ravel(), atol=3.e-6, rtol=2.e-5)


def test_non_cage_face_sets_are_rejected():
    assert _fullerene_face_diagonal_specs((6,) * 6,
        ((1,2),(2,3),(3,4),(4,5),(5,6),(6,1)),
        ((1,2,3,4,5,6),(6,5,4,3,2,1))) == ()
