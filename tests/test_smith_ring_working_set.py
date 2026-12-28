"""Regress real macrocycle rank loss without launching electronic jobs."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from matrix_chem import Primitive, grad_primitive
from matrix_smith.ring_working_set import complete_ring_working_set, RingWorkingSetError
from matrix_smith.runtime.gicforge_python import GICForgePythonCoordinate, GICForgePythonModel

CASES = json.loads(
    (Path(__file__).parent / "fixtures/ring_working_set/macrocycle.json").read_text()
)["cases"]


def load(case):
    coordinates = tuple(
        GICForgePythonCoordinate(
            name=c["name"],
            block=c["block"],
            type_index=c["type_index"],
            terms=tuple(
                (p["coefficient"], Primitive(p["kind"], tuple(p["atoms"]), p["mode"]))
                for p in c["terms"]
            ),
        )
        for c in case["coordinates"]
    )
    model = GICForgePythonModel(
        atom_symbols=tuple(case["atom_symbols"]),
        atomic_numbers=tuple(case["atomic_numbers"]),
        coordinates_angstrom=tuple(map(tuple, case["reference_coordinates_angstrom"])),
        primitive_candidates=coordinates,
        coordinates=coordinates,
        target_rank=case["target_rank"],
        primitive_fallback=False,
        diagnostics={"regression_source": case["source_commit"]},
    )
    return model, np.array(case["evaluated_coordinates_angstrom"])


def complete(model, q, case, **kwargs):
    return complete_ring_working_set(
        model, q, rings=case["rings"], topology_bonds=case["topology_bonds"], **kwargs
    )


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['family']}-{c['start']}")
def test_observed_rank_loss_recovers_without_replacing_native_ring_variables(case):
    model, q = load(case)
    original_diagnostics = dict(model.diagnostics)
    result = complete(model, q, case)
    assert result.audit["completion_used"]
    assert result.audit["before"]["condition"] > 10000
    assert result.audit["after"]["rank"] == model.target_rank == 78
    assert result.audit["after"]["condition"] < 100
    assert result.model.coordinates[:78] == model.coordinates
    assert model.diagnostics == original_diagnostics
    assert result.model.target_rank == model.target_rank
    assert result.model.coordinates_angstrom == model.coordinates_angstrom
    assert len(result.model.coordinates) == 90
    ring_before = tuple(c for c in model.coordinates if c.type_index == 15)
    assert len(ring_before) == 9
    assert tuple(c for c in result.model.coordinates if c.type_index == 15) == ring_before
    assert all(c.terms[0][1].kind == "angle" for c in result.model.coordinates[78:])
    # The exported redundant set keeps the same molecular vibrational space.
    definition = result.model.to_definition()
    assert definition.u_matrix.shape[1] == 90
    assert tuple(definition.names[:78]) == tuple(c.name for c in model.coordinates)
    assert complete(model, q, case).audit == result.audit
    again = complete(result.model, q, case)
    assert again.model is result.model
    assert not again.audit["completion_used"]
    assert len(again.model.coordinates) == 90


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['family']}-{c['start']}")
def test_completion_agrees_with_real_gaussian_continuation_bends(case):
    model, q = load(case)
    result = complete(model, q, case)
    # The completed electronic calculations append every endocyclic bend.
    ring = tuple(case["rings"][0])
    actual_rows = [
        grad_primitive(Primitive("angle", (ring[i - 1], atom, ring[(i + 1) % len(ring)])), q)
        for i, atom in enumerate(ring)
    ]
    expected_rows = [grad_primitive(c.terms[0][1], q) for c in result.model.coordinates[78:]]
    for row in expected_rows:
        assert any(np.allclose(row, other, atol=1e-12, rtol=1e-12) for other in actual_rows)


def test_completion_is_invariant_under_rigid_motion_and_atom_relabeling():
    case = CASES[0]
    model, q = load(case)
    result = complete(model, q, case)
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = complete(model, q @ rotation + np.array([3.0, 4.0, -2.0]), case)
    assert moved.audit["after"]["condition"] == pytest.approx(
        result.audit["after"]["condition"], rel=1e-10
    )
    perm = np.random.default_rng(1281).permutation(len(q))
    inverse = np.argsort(perm)

    def remap(c):
        return replace(
            c,
            terms=tuple(
                (w, replace(p, atoms=tuple(int(inverse[i]) for i in p.atoms))) for w, p in c.terms
            ),
        )

    remapped = replace(
        model,
        atom_symbols=tuple(model.atom_symbols[i] for i in perm),
        atomic_numbers=tuple(model.atomic_numbers[i] for i in perm),
        coordinates_angstrom=tuple(map(tuple, np.array(model.coordinates_angstrom)[perm])),
        coordinates=tuple(map(remap, model.coordinates)),
    )
    remapped_case = {
        **case,
        "rings": [[int(inverse[i]) for i in r] for r in case["rings"]],
        "topology_bonds": [[int(inverse[i]) for i in b] for b in case["topology_bonds"]],
    }
    reordered = complete(remapped, q[perm], remapped_case)
    assert reordered.audit["after"]["condition"] == pytest.approx(
        result.audit["after"]["condition"], rel=1e-10
    )
    assert reordered.audit["after"]["rank"] == 78


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maximum_condition": float("nan")},
        {"maximum_condition": 0},
        {"relative_rank_tolerance": 0},
        {"relative_rank_tolerance": 1},
    ],
)
def test_invalid_policy_is_rejected(kwargs):
    model, q = load(CASES[0])
    with pytest.raises(RingWorkingSetError):
        complete(model, q, CASES[0], **kwargs)


def test_invalid_geometry_and_topology_fail_without_mutating_model():
    model, q = load(CASES[0])
    for geometry in [q[:-1], np.full_like(q, np.nan)]:
        with pytest.raises(RingWorkingSetError):
            complete(model, geometry, CASES[0])
    for rings in [[], [[0, 1, 0]], [[0, 1, 2, 5]], [[True, 1, 2]], [[0, 1, len(q)]]]:
        with pytest.raises(RingWorkingSetError):
            complete_ring_working_set(
                model, q, rings=rings, topology_bonds=CASES[0]["topology_bonds"]
            )
    with pytest.raises(RingWorkingSetError, match="do not restore"):
        complete(model, q, CASES[0], maximum_condition=1.01)
    assert len(model.coordinates) == 78
    assert "ring_working_set_completion" not in model.diagnostics


def test_rank_decision_is_independent_of_coordinate_scaling():
    case = CASES[0]
    model, q = load(case)
    factors = np.geomspace(1e-4, 1e4, len(model.coordinates))
    scaled = replace(
        model,
        coordinates=tuple(
            replace(c, terms=tuple((w * factor, p) for w, p in c.terms))
            for c, factor in zip(model.coordinates, factors)
        ),
    )
    first = complete(model, q, case)
    second = complete(scaled, q, case)
    assert second.audit["completion_used"]
    assert second.audit["after"]["condition"] == pytest.approx(
        first.audit["after"]["condition"], rel=1e-9
    )
    assert second.model.coordinates[:78] == scaled.coordinates


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['family']}-{c['start']}")
def test_finite_optimization_basis_is_stable_before_and_after_large_motion(case):
    from matrix_smith.ring_working_set import prepare_ring_optimization_working_set

    model, q = load(case)
    result = prepare_ring_optimization_working_set(
        model,
        np.array(model.coordinates_angstrom),
        rings=case["rings"],
        topology_bonds=case["topology_bonds"],
    )
    assert len(result.model.coordinates) == 81
    assert result.model.diagnostics["final_count"] == 81
    assert result.model.diagnostics["redundant_working_set"]
    assert sum(result.model.diagnostics["final_counts_by_block"].values()) == 81
    assert tuple(c for c in result.model.coordinates if c.type_index == 15) == tuple(
        c for c in model.coordinates if c.type_index == 15
    )
    assert len(result.audit["replaced_angle_combinations"]) == 9
    assert result.audit["after"]["rank"] == 78
    assert result.audit["after"]["condition"] < 100
    continued = prepare_ring_optimization_working_set(
        result.model, q, rings=case["rings"], topology_bonds=case["topology_bonds"]
    )
    assert continued.model is result.model
    assert continued.audit["after"]["rank"] == 78
    assert continued.audit["after"]["condition"] < 100


def test_public_builder_exposes_the_finite_optimization_working_set():
    from matrix_smith.runtime.gicforge_python import build_gicforge_python_model

    case = CASES[0]
    options = dict(
        topology_bonds=case["topology_bonds"],
        frozen_rings=tuple(map(tuple, case["rings"])),
        frozen_aromatic_atoms=frozenset(),
        primitive_fallback=False,
    )
    standard = build_gicforge_python_model(
        case["atom_symbols"], np.array(case["reference_coordinates_angstrom"]), **options
    )
    robust = build_gicforge_python_model(
        case["atom_symbols"],
        np.array(case["reference_coordinates_angstrom"]),
        ring_optimization=True,
        **options,
    )
    assert len(standard.coordinates) == 78
    assert len(robust.coordinates) == 81
    assert robust.diagnostics["final_count"] == 81
    assert tuple(c for c in robust.coordinates if c.type_index == 15) == tuple(
        c for c in standard.coordinates if c.type_index == 15
    )
