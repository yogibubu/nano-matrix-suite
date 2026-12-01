from pathlib import Path

from matrix_gaussian import diagnose_gdv_sonic_log


def test_gdv_sonic_log_diagnostic_distinguishes_running_pass_and_rank_failure(tmp_path: Path):
    path = tmp_path / "sonic.log"
    path.write_text("#p opt=readallgic\n Full point group CS\n NTRed=45 NRank=45\n")
    running = diagnose_gdv_sonic_log(path, expected_rank=45, expected_point_group="Cs")
    assert running["status"] == "RUNNING"
    assert running["last_rank"] == [45, 45]

    path.write_text(
        path.read_text()
        + " Frequencies -- 100.0 200.0 300.0\n NImag=0\n Normal termination of Gaussian DV\n"
    )
    passed = diagnose_gdv_sonic_log(
        path,
        expected_rank=45,
        expected_point_group="Cs",
        require_frequency=True,
        require_no_imaginary=True,
    )
    assert passed["status"] == "PASS"
    assert passed["frequency_count"] == 3

    path.write_text(
        "#p opt=readallgic\n NTRed=45 NRank=44\n Some coordinates are missing.\n"
        "Error in internal coordinate system.\n"
    )
    failed = diagnose_gdv_sonic_log(path, expected_rank=45)
    assert failed["status"] == "FAILED"
    assert failed["last_rank"] == [45, 44]
    assert failed["fatal_markers"]
