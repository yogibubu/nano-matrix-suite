from matrix_core import build_molecule_scientific_report
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline


def test_scientific_report_collects_minimum_ts_and_hbond_data():
    report = build_molecule_scientific_report(
        molecule_id="glycine",
        protocol_stages=["SENTINEL-basin-definition", "ZAFF-fast-GA"],
        records=[
            {"id": "m1", "basin": "I", "medoid": True, "energy_xtb": -10.1, "energy_l0": -9.9,
             "frequencies_cm1": [20.0, 1100.0], "h_bonds": ["NH2--O=C"], "classification": "minimum"},
            {"id": "ts", "basin": "II", "medoid": True, "energy_xtb": -10.0, "energy_l0": -9.8,
             "frequencies_cm1": [-61.0, 1000.0], "h_bonds": [], "classification": "transition_state_candidate"},
        ],
    )
    assert report["schema"] == "matrix.keymaker.molecule-scientific-report.v1"
    assert report["counts"] == {"records": 2, "minima": 1, "transition_states": 1}
    assert report["records"][0]["h_bonds"] == ["NH2--O=C"]


def test_pipeline_registers_molecule_report_as_exploitation_artifact(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.write_molecule_scientific_report(
        "glycine",
        [{"id": "m1", "basin": "I", "medoid": True, "energy_xtb": -1.0, "energy_l0": -0.9,
          "h_bonds": [], "classification": "minimum"}],
    )
    output = tmp_path / "keymaker-pipeline" / "exploitation" / "scientific-report.json"
    assert output.is_file()
    assert any(item["role"] == "molecule_scientific_report" for item in pipeline.state.menus["exploitation"].outputs)
