from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    LOCAL_COORDINATION_TEMPLATES,
    LocalPerceptionSettings,
    PerceptionNoiseModel,
    PerceptionNoiseSettings,
    read_geometry,
)
from matrix_chem.topology.elements import atomic_number
from matrix_oracle import (
    PerceptionAuditPolicy,
    audit_perception_robustness,
    perceive_local_perception_domains,
    perceive_oracle_state,
)


def _noise(natoms: int, amplitude: float, count: int = 4) -> PerceptionNoiseSettings:
    return PerceptionNoiseSettings(
        PerceptionNoiseModel(
            category="NUMERICAL",
            representation="BOUND",
            natoms=natoms,
            amplitude_angstrom=amplitude,
        ),
        perturbation_count=count,
    )


def test_quasi_symmetric_water_requires_explicit_project_or_retain() -> None:
    geometry = np.asarray(
        (
            (0.0000, 0.0000, 0.0000),
            (0.7586, 0.0000, 0.5043),
            (-0.7580, 0.0102, 0.5080),
        )
    )
    state = perceive_oracle_state((8, 1, 1), geometry)
    assert state.strict_group in {"Cs", "C1"}
    assert state.proposed_group == "C2v"

    undecided = audit_perception_robustness(
        (8, 1, 1), geometry, _noise(3, 1.0e-4), symmetry_decision=None
    )
    retained = audit_perception_robustness(
        (8, 1, 1), geometry, _noise(3, 1.0e-4), symmetry_decision="RETAIN"
    )
    projected = audit_perception_robustness(
        (8, 1, 1), geometry, _noise(3, 1.0e-4), symmetry_decision="PROJECT"
    )
    assert undecided.status == undecided.symmetry_decision == "REQUIRES_DECISION"
    assert retained.status == projected.status == "ROBUST"
    assert retained.reference_state_hash == projected.reference_state_hash
    assert min(item.stability_fraction for item in retained.decisions) == 1.0


def test_genuinely_asymmetric_water_is_not_promoted_to_c2v() -> None:
    geometry = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.10, 1.05, 0.08))
    )
    state = perceive_oracle_state((8, 1, 1), geometry)
    assert state.strict_group != "C2v"
    assert state.proposed_group != "C2v"


@pytest.mark.parametrize(
    ("coordination", "template_index", "template_name", "expected_group"),
    (
        (4, 0, "TETRAHEDRAL", "Td"),
        (4, 1, "SQUARE_PLANAR", "D4h"),
        (5, 0, "TRIGONAL_BIPYRAMIDAL", "D3h"),
        (5, 1, "SQUARE_PYRAMIDAL", "C4v"),
        (6, 0, "OCTAHEDRAL", "Oh"),
        (6, 1, "TRIGONAL_PRISMATIC", "D3h"),
        (7, 0, "PENTAGONAL_BIPYRAMIDAL", "D5h"),
        (7, 1, "CAPPED_OCTAHEDRAL", "C3v"),
        (8, 0, "SQUARE_ANTIPRISMATIC", "D4d"),
        (8, 1, "DODECAHEDRAL_LIKE", "D2d"),
        (9, 0, "TRICAPPED_TRIGONAL_PRISMATIC", "D3h"),
        (9, 1, "CAPPED_SQUARE_ANTIPRISMATIC", "C4v"),
        (10, 0, "BICAPPED_SQUARE_ANTIPRISMATIC", "D4d"),
        (10, 1, "BICAPPED_DODECAHEDRAL", "D2d"),
        (11, 0, "CAPPED_ICOSAHEDRAL", "C5v"),
        (11, 1, "OCTADECAHEDRAL", "C2v"),
        (12, 0, "ICOSAHEDRAL", "Ih"),
        (12, 1, "CUBOCTAHEDRAL", "Oh"),
        (12, 2, "HEXAGONAL_BIPYRAMIDAL", "D6h"),
        (12, 3, "ANTICUBOCTAHEDRAL", "D3h"),
        (13, 0, "CAPPED_CUBOCTAHEDRAL", "C3v"),
        (14, 0, "BICAPPED_HEXAGONAL_ANTIPRISMATIC", "D6d"),
    ),
)
@pytest.mark.parametrize("distorted", (False, True))
def test_oracle_owns_every_cn4_through_cn14_template_decision(
    coordination,
    template_index,
    template_name,
    expected_group,
    distorted,
) -> None:
    template = LOCAL_COORDINATION_TEMPLATES[coordination][template_index]
    directions = np.asarray(template.directions, dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    permutation = np.random.default_rng(1700 + coordination).permutation(coordination)
    directions = directions[permutation]
    if distorted:
        distortion = 0.002 if coordination == 11 else 0.025
        directions[0] += distortion * np.asarray((1.0, -0.6, 0.4), dtype=float)
        directions[0] /= np.linalg.norm(directions[0])
    rotation = np.asarray(
        ((0.36, -0.48, 0.80), (0.80, 0.60, 0.00), (-0.48, 0.64, 0.60)),
        dtype=float,
    )
    coordinates = np.vstack((np.zeros((1, 3)), 1.6 * directions @ rotation.T))
    domain = perceive_local_perception_domains(
        (26,) + (1,) * coordination,
        coordinates,
        tuple((0, atom) for atom in range(1, coordination + 1)),
        (),
        effective_atomic_numbers=(26.0,) + (1.0,) * coordination,
    )[0]
    decision = domain.template_decision

    assert decision is not None
    assert decision.status == "FROZEN"
    assert decision.selected_template == template_name
    assert decision.best_template == template_name
    assert domain.proposed_group == expected_group
    assert domain.members == tuple(range(2, coordination + 2))
    assert tuple(len(item.members) for item in domain.equivalence_classes) == (coordination,)


def test_methane_and_distorted_high_coordination_templates_are_oracle_owned() -> None:
    tetrahedron = np.asarray(
        ((1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0))
    ) / np.sqrt(3.0)
    methane = np.vstack((np.zeros((1, 3)), 1.09 * tetrahedron))
    domains = perceive_local_perception_domains(
        (6, 1, 1, 1, 1),
        methane,
        tuple((0, atom) for atom in range(1, 5)),
        (),
        effective_atomic_numbers=(6.0, 1.0, 1.0, 1.0, 1.0),
    )
    assert domains[0].proposed_group == "Td"
    assert tuple(len(item.members) for item in domains[0].equivalence_classes) == (4,)

    root = Path(__file__).resolve().parents[1] / "examples" / "local_pseudosymmetry"
    expectations = (
        (
            root / "sf6_distorted.xyz",
            LocalPerceptionSettings(
                zeff_tolerance=1.0e-1,
                distance_tolerance_angstrom=5.0e-2,
            ),
            "OCTAHEDRAL",
            "Oh",
        ),
        (
            root / "zrf8_square_antiprismatic.xyz",
            LocalPerceptionSettings(),
            "SQUARE_ANTIPRISMATIC",
            "D4d",
        ),
    )
    for source, settings, template, group in expectations:
        geometry = read_geometry(source)
        numbers = tuple(atomic_number(symbol) for symbol in geometry.atoms)
        records = perceive_local_perception_domains(
            numbers,
            np.asarray(geometry.coordinates_angstrom),
            tuple((0, atom) for atom in range(1, len(numbers))),
            (),
            effective_atomic_numbers=tuple(float(value) for value in numbers),
            settings=settings,
        )
        decision = records[0].template_decision
        assert decision is not None
        assert decision.selected_template == template
        assert decision.margin > settings.template_min_margin
        assert records[0].proposed_group == group
        assert tuple(len(item.members) for item in records[0].equivalence_classes) == (
            len(numbers) - 1,
        )


def test_heteroleptic_and_near_tie_cases_do_not_create_false_equivalence() -> None:
    octahedron = np.asarray(LOCAL_COORDINATION_TEMPLATES[6][0].directions, dtype=float)
    heteroleptic = perceive_local_perception_domains(
        (26, 9, 9, 9, 9, 17, 17),
        np.vstack((np.zeros((1, 3)), 1.9 * octahedron)),
        tuple((0, atom) for atom in range(1, 7)),
        (),
        effective_atomic_numbers=(26.0, 9.0, 9.0, 9.0, 9.0, 17.0, 17.0),
    )[0]
    assert sorted(len(item.members) for item in heteroleptic.equivalence_classes) == [2, 4]
    assert heteroleptic.proposed_group != "Oh"

    first, second = LOCAL_COORDINATION_TEMPLATES[6]
    candidates = []
    for fraction in np.linspace(0.0, 1.0, 201):
        directions = (
            (1.0 - fraction) * np.asarray(first.directions)
            + fraction * np.asarray(second.directions)
        )
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        probe = perceive_local_perception_domains(
            (26,) + (9,) * 6,
            np.vstack((np.zeros((1, 3)), directions)),
            tuple((0, atom) for atom in range(1, 7)),
            (),
            effective_atomic_numbers=(26.0,) + (9.0,) * 6,
            settings=LocalPerceptionSettings(
                template_rms_threshold=1.0,
                template_min_margin=0.0,
            ),
        )[0]
        candidates.append((probe.template_decision.margin, directions))
    margin, directions = min(candidates, key=lambda item: item[0])
    ambiguous = perceive_local_perception_domains(
        (26,) + (9,) * 6,
        np.vstack((np.zeros((1, 3)), directions)),
        tuple((0, atom) for atom in range(1, 7)),
        (),
        effective_atomic_numbers=(26.0,) + (9.0,) * 6,
        settings=LocalPerceptionSettings(
            template_rms_threshold=1.0,
            template_min_margin=margin + 1.0e-6,
        ),
    )[0]
    assert ambiguous.template_decision is not None
    assert ambiguous.template_decision.status == "AMBIGUOUS"
    assert ambiguous.template_decision.selected_template is None


def test_covalent_boundary_is_reported_as_topology_transition() -> None:
    geometry = np.asarray(((0.0, 0.0, 0.0), (1.86, 0.0, 0.0)))
    audit = audit_perception_robustness(
        (6, 6), geometry, _noise(2, 5.0e-2, count=2), symmetry_decision="RETAIN",
        policy=PerceptionAuditPolicy(transitional_contact_policy="pauling-only")
    )
    assert audit.status == "TOPOLOGY_TRANSITION"
    assert "TOPOLOGY_TRANSITION TRUE" in audit.diagnostics
    topology = next(item for item in audit.decisions if item.decision_id == "PRIMARY_TOPOLOGY")
    assert topology.stability_fraction < 1.0
    assert topology.fallback == "TOPOLOGY_TRANSITION_OR_EXPLICIT_DECISION"


def test_equivalent_fragment_permutation_preserves_canonical_state() -> None:
    water = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239987, 0.926627, 0.0))
    )
    coordinates = np.vstack((water, water + np.asarray((8.0, 1.3, 0.7))))
    numbers = (8, 1, 1, 8, 1, 1)
    reference = perceive_oracle_state(numbers, coordinates)
    permutation = (3, 4, 5, 0, 1, 2)
    relabeled = perceive_oracle_state(
        tuple(numbers[index] for index in permutation), coordinates[list(permutation)]
    )
    assert reference.topology_hash == relabeled.topology_hash
    assert reference.state_hash == relabeled.state_hash
    assert reference.decisions == relabeled.decisions


def test_audit_policy_serializes_the_explicit_local_threshold_choice() -> None:
    policy = PerceptionAuditPolicy(
        local_perception_settings=LocalPerceptionSettings(
            distance_tolerance_angstrom=5.0e-2
        )
    )
    assert policy.local_perception_settings.distance_tolerance_angstrom == pytest.approx(5.0e-2)
