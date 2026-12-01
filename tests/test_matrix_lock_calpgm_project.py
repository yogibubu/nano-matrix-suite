from __future__ import annotations

import numpy as np
import pytest

from matrix_rovib import (
    build_local_channel_fit_setup,
    infer_calpgm_local_channel,
    local_channel_operator_frontier,
    parse_calpgm_assigned_lines_auto,
    select_local_channel_fit_hierarchy,
)


def _model(state_count: int = 2):
    rows = (
        (10099, 10000.0, "A"),
        (20099, 5000.0, "B"),
        (30099, 3000.0, "C"),
        (11, 20.0, "E"),
        (610001, 40.0, "Fab"),
        (611201, 1.0e-12, "FabJJK"),
    )
    return {
        "schema": "matrix.lock.calpgm_model.v1",
        "control": {"parameter_count": len(rows)},
        "options": [{"nvib": state_count, "reduction": "s", "spin_degeneracy_code": 1}],
        "parameters": [
            {
                "identifier": identifier,
                "value": value,
                "uncertainty_or_constraint": 1.0,
                "label": label,
                "ratio_constrained": False,
            }
            for identifier, value, label in rows
        ],
    }


def test_calpgm_line_layout_is_discovered_without_molecule_rules():
    quantum = (2, 1, 2, 1, 1, 0, 1, 0)
    text = "".join(f"{value:3d}" for value in quantum) + f"{12345.678:15.6f} {0.025:10.6f}\n"
    rows = parse_calpgm_assigned_lines_auto(
        text, quantum_names=("J", "Ka", "Kc", "state"),
    )
    assert rows[0]["upper"] == {"J": 2, "Ka": 1, "Kc": 2, "state": 1}
    assert rows[0]["lower"] == {"J": 1, "Ka": 0, "Kc": 1, "state": 0}


def test_calpgm_negative_uncertainty_converts_wavenumbers_to_mhz():
    quantum = (2, 1, 1, 0)
    text = "".join(f"{value:3d}" for value in quantum) + f"{3.25:15.6f} {-0.0007:10.6f}\n"
    row = parse_calpgm_assigned_lines_auto(text, quantum_names=("J", "state"))[0]

    assert row["wavenumber_input"]
    assert row["frequency_MHz"] == pytest.approx(3.25 * 29979.2458)
    assert row["uncertainty_MHz"] == pytest.approx(0.0007 * 29979.2458)


def test_local_channel_topology_and_order_are_inferred():
    specification = infer_calpgm_local_channel(_model())
    assert specification["distortion_order"] == 4
    assert specification["ras_interactions"] == [
        {"left": 0, "right": 1, "axes": "ab", "order": 8}
    ]
    quadratic = np.zeros((3, 3, 2, 2))
    quadratic[0, 0, 0, 0] = quadratic[0, 0, 1, 1] = 10000.0
    quadratic[1, 1, 0, 0] = quadratic[1, 1, 1, 1] = 5000.0
    quadratic[2, 2, 0, 0] = quadratic[2, 2, 1, 1] = 3000.0
    quadratic[0, 1, 0, 1] = quadratic[1, 0, 0, 1] = 40.0
    setup = build_local_channel_fit_setup(
        np.array([0.0, 40.0]), quadratic, calpgm_model=_model(),
    )
    assert setup["ras_interactions"][0].axes == "ab"
    assert "FJJK_ab_0_1_MHz" in setup["predicates"]


def test_unsupported_topology_routes_to_general_backend():
    with pytest.raises(ValueError, match="native CALPGM backend"):
        infer_calpgm_local_channel(_model(state_count=3))


def test_hierarchy_uses_holdout_and_prospective_rows_not_training_rms():
    def candidate(parameters, training, holdout, prospective):
        return {
            "success": True,
            "metrics": {
                "parameter_count": parameters, "data_rank": parameters,
                "augmented_rank": parameters, "training_rms_MHz": training,
                "datasets": {
                    "fit_range_holdout": {"rms_MHz": holdout},
                    "J_extrapolation": {"rms_MHz": prospective},
                },
            },
        }

    result = select_local_channel_fit_hierarchy({
        "sextic": candidate(10, 0.5, 0.6, 1.0),
        "octic": candidate(12, 0.1, 0.62, 0.4),
        "overfit": candidate(14, 0.01, 0.9, 0.2),
    })
    assert result["selected"] == "octic"
    assert result["selection_uses_training_rms"] is False


def test_operator_frontier_reports_next_systematic_orders():
    result = local_channel_operator_frontier(_model(), {
        "distortion_order": 4,
        "selection": {"ras_interactions": [{"order": 8}]},
    })
    assert result["declared_inventory_complete"] is True
    assert [row["order"] for row in result["next_systematic_families"]] == [6, 10]
