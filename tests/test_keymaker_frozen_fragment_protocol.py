from __future__ import annotations

from matrix_cypher import deduplicate_exact_equivalent_structure_records
from matrix_core import validate_frozen_keymaker_stage_sequence
from matrix_gaussian import classify_stationary_point
from matrix_gui.owner_engines.keymaker_pipeline import keymaker_five_menu_protocol


def test_frozen_fragment_protocol_covers_the_full_exploration_exploitation_chain():
    protocol = keymaker_five_menu_protocol()["frozen_fragment_protocol"]
    assert protocol["status"] == "frozen"
    assert protocol["stages"] == [
        "SENTINEL-basin-definition",
        "ZAFF-fast-GA",
        "CYPHER-reduction-and-medoid-selection",
        "exact-equivalent-geometry-deduplication",
        "xTB-medoid-optimization",
        "ORACLE-GDV32-L0-single-point",
        "ORACLE-GDV32-L0-optimization-and-Hessian",
    ]
    assert protocol["exploration"]["engine"] == "ZAFF-fast"
    assert protocol["stage_graph"][1]["labels"]["it"] == "Esplorazione GA ZAFF-fast"
    assert protocol["stage_graph"][-1]["owner"] == "ORACLE/GDV32"
    assert protocol["ga"]["owner"] == "ZAFF-fast"
    assert protocol["ga"]["repetitions_per_basin"] == 3
    assert protocol["cypher"]["preclustering_rmsd_angstrom"] == 0.75
    assert protocol["cypher"]["final_exploration_rmsd_angstrom"] == 0.25
    assert protocol["deduplication"]["energy_only_merging"] is False
    assert protocol["l0_opt_freq"]["imaginary_mode_rescue"]


def test_frozen_stage_sequence_rejects_skipping_zaff_fast():
    assert validate_frozen_keymaker_stage_sequence(protocol_stages := [
        "SENTINEL-basin-definition",
        "ZAFF-fast-GA",
    ]) == tuple(protocol_stages)
    try:
        validate_frozen_keymaker_stage_sequence([
            "SENTINEL-basin-definition",
            "CYPHER-reduction-and-medoid-selection",
        ])
    except ValueError as exc:
        assert "invalid frozen KEYMAKER stage sequence" in str(exc)
    else:
        raise AssertionError("stage skipping must be rejected")


def test_frozen_fragment_result_requires_declared_protocol_stages(tmp_path):
    from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline

    pipeline = KeymakerPipeline(tmp_path)
    pipeline.state.menus["exploration"].result_path = str(tmp_path / "result.json")
    pipeline.state.menus["exploration"].request_path = str(tmp_path / "request.json")
    (tmp_path / "request.json").write_text(
        '{"options": {"frozen_fragment_protocol": true}}\n', encoding="utf-8"
    )
    (tmp_path / "result.json").write_text(
        '{"schema": "matrix.keymaker.menu_result.v1", "menu": "exploration", "status": "complete", "outputs": []}\n',
        encoding="utf-8",
    )
    try:
        pipeline.refresh_menu_result("exploration")
    except ValueError as exc:
        assert "protocol_stages" in str(exc)
    else:
        raise AssertionError("frozen results without protocol stages must be rejected")


def test_frozen_protocol_classifies_ts_and_deduplicates_only_geometry_copies():
    classification = classify_stationary_point([65.0, -61.9, 1200.0])
    assert classification.kind == "transition_state_candidate"
    assert classification.rescue_displacements == (-1, 1)

    records = [
        {"id": "a", "atoms": ["H", "H"], "coordinates_angstrom": [[0, 0, 0], [0, 0, 0.74]], "energy_hartree": -1.0},
        {"id": "b", "atoms": ["H", "H"], "coordinates_angstrom": [[0, 0, 0], [0, 0, 0.7401]], "energy_hartree": -0.9},
        {"id": "c", "atoms": ["H", "H"], "coordinates_angstrom": [[0, 0, 0], [0, 0, 1.10]], "energy_hartree": -0.8},
    ]
    reduced = deduplicate_exact_equivalent_structure_records(records, (), tolerance_angstrom=0.005)
    assert reduced.original_count == 3
    assert reduced.unique_count == 2
    assert {row["id"] for row in reduced.records} == {"a", "c"}
