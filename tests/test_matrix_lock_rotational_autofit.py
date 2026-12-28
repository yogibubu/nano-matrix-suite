from matrix_rovib.rotational_autofit import (
    _multiplet_assignments,
    _multiplet_observations,
)


def test_same_rotational_transition_can_refine_without_assigning_f():
    def line(id_, frequency, upper_ka, two_f):
        return {
            "id": id_,
            "frequency_MHz": frequency,
            "upper": {"N": 2, "Ka": upper_ka, "Kc": 2, "two_F": two_f},
            "lower": {"N": 1, "Ka": 0, "Kc": 1, "two_F": 2},
        }

    first, same_parent, other_parent = (
        line("primary", 100.00, 0, 4),
        line("other F", 100.03, 0, 2),
        line("other parent", 100.05, 1, 4),
    )

    def ambiguous(id_, alternative):
        return {
            "status": "ambiguous",
            "peak": {"id": id_, "frequency_MHz": 100.01, "uncertainty_MHz": 0.02},
            "transition": first,
            "candidates": [
                {"catalogue_id": "primary", "global_cost_increase": 0.0},
                {"catalogue_id": alternative, "global_cost_increase": 0.5},
            ],
        }

    report = {
        "search": {"ambiguity_cost": 2.0},
        "rows": [
            ambiguous("resolved parent", "other F"),
            ambiguous("competing parent", "other parent"),
            ambiguous("could be unassigned", None),
        ],
    }
    rotational = _multiplet_assignments(report, [first, same_parent, other_parent])
    assert len(rotational) == 1
    assert rotational[0]["status"] == "rotational_parent_only"
    assert rotational[0]["hyperfine_candidates"] == ["primary", "other F"]
    assert rotational[0]["rotational_parent"] == ((2, 0, 2), (1, 0, 1))
    observations = _multiplet_observations([], rotational)
    assert observations[0]["uncertainty_MHz"] > 0.02
    assert observations[0]["label"] == "resolved parent"
    assert report["rows"][0]["status"] == "ambiguous"


def test_measured_combination_difference_selects_the_shared_level_match():
    from matrix_rovib.assignment_search import propose_spectral_assignments

    catalog = [
        dict(
            id=name,
            lower={"state_id": low},
            upper={"state_id": high},
            frequency_MHz=f,
            uncertainty_MHz=0.1,
            family="rotation",
        )
        for name, low, high, f in (
            ("ab", "a", "b", 100.08),
            ("ac", "a", "c", 150.0),
            ("bd", "b", "d", 170.0),
            ("cd", "c", "d", 120.0),
        )
    ]
    peaks = [
        dict(id=name, frequency_MHz=f, uncertainty_MHz=0.02)
        for name, f in (
            ("cycle", 100.00),
            ("contaminant", 100.14),
            ("ac", 150.0),
            ("bd", 170.0),
            ("cd", 120.0),
        )
    ]
    plain = propose_spectral_assignments(peaks, catalog, ambiguity_cost=2.0)
    result = propose_spectral_assignments(
        peaks, catalog, ambiguity_cost=2.0, combination_difference_weight=3.0
    )
    assert plain["rows"][1]["catalogue_id"] == "ab"
    assert result["rows"][0]["catalogue_id"] == "ab"
    assert result["rows"][0]["status"] == "accepted"
    assert result["rows"][1]["status"] == "unassigned"
    assert result["search"]["combination_differences"]["supported_cycles"] == 1
