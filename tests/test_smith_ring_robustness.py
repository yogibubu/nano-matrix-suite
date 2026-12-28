"""Regress frozen molecular failures from the ChEMBL ring survey."""
import json
from pathlib import Path

import numpy as np
import pytest
from matrix_chem import grad_primitive
from matrix_smith.ring_reconstruction import (
    cremer_pople_cartesian_components,
    detach_ring_system_substituents,
    reconstruct_ring_system_from_cp,
    reposition_ring_substituents,
)
from matrix_smith.runtime.gicforge_python import build_gicforge_python_model

CASES = json.loads(
    (Path(__file__).parent / "fixtures/ring_working_set/ring_robustness_regressions.json").read_text()
)["cases"]
TRIANGLE_CASES = [case for case in CASES if case["has_triangle"]]


@pytest.mark.parametrize("case", TRIANGLE_CASES, ids=lambda c: c["chembl_id"])
def test_transport_preserves_triangles_inside_larger_ring_systems(case):
    q = np.array(case["coordinates_angstrom"])
    plan = detach_ring_system_substituents(q, case["bonds"], case["rings"])
    result = reconstruct_ring_system_from_cp(
        q, case["selected_ring"], case["core_atoms"], case["bonds"], case["target_CP_angstrom"]
    )
    final = reposition_ring_substituents(plan, result.coordinates)
    assert result.converged
    assert np.max(np.abs(
        cremer_pople_cartesian_components(final[case["selected_ring"]])
        - np.array(case["target_CP_angstrom"])
    )) < 1e-7
    original_lengths = np.array([np.linalg.norm(q[a] - q[b]) for a, b in case["bonds"]])
    final_lengths = np.array([np.linalg.norm(final[a] - final[b]) for a, b in case["bonds"]])
    assert np.max(np.abs(final_lengths - original_lengths)) < 1e-7
    assert np.array_equal(q, np.array(case["coordinates_angstrom"]))


def test_primitive_completion_exports_distinct_names_without_losing_molecular_rank():
    case = next(c for c in CASES if c["chembl_id"] == "CHEMBL101")
    q = np.array(case["coordinates_angstrom"])
    model = build_gicforge_python_model(
        case["symbols"], q, topology_bonds=case["bonds"],
        primitive_fallback=True, ring_puckering_model="charm", ring_optimization=True,
    )
    names = model.to_definition().names
    assert len(set(name.casefold() for name in names)) == len(names)
    assert all(name.isalnum() for name in names)
    assert any(c.type_index == 15 for c in model.coordinates)
    rows = np.array([
        sum(coefficient * grad_primitive(primitive, q).ravel()
            for coefficient, primitive in coordinate.terms)
        for coordinate in model.coordinates
    ])
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    assert np.count_nonzero(np.linalg.svd(rows, compute_uv=False) > 1e-7) == 3 * len(q) - 6
