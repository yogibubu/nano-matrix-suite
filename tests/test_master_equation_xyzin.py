import numpy as np
import pytest
from matrix_kinetics.master_equation.xyzin import read_request, write_request, read_result
from matrix_kinetics.master_equation import run_file


def request():
    return dict(
        schema="matrix.kinetics.master_equation.network_request.v1",
        mode="numerical_diagnostic",
        energy_reference="zero",
        temperatures_K=[300],
        pressures_Pa=[0],
        wells=[
            dict(well="A", energy_cm=[50], width_cm=[100], log_counts=[0], included_sectors=["SAM"])
        ],
        product_channels=[dict(well="A", name="P", rates_s1=[2])],
        preparation=dict(population=[1]),
        analysis=dict(kind="time_evolution", times_s=[0, 1]),
        execution=dict(workers=1, cpu_budget=1),
    )


def test_xyzin_roundtrip_preserves_geometry_other_sections_and_invalidates_old_result(tmp_path):
    source = tmp_path / "in.xyzin"
    destination = tmp_path / "out.xyzin"
    original = "1\nshared molecule\nH 0 0 0\n\n#BASIC\nSCHEMA oracle.xyz.basic.v1\nT_K = 300\n\n#KINETICS\nMODEL = TST_RRKM\n"
    source.write_text(original)
    r = request()
    write_request(source, r)
    assert read_request(source) == r
    result = run_file(source, destination)
    assert destination.read_text().startswith(original)
    assert read_result(destination) == result
    np.testing.assert_allclose(result["rows"][0]["populations"], [[1], [np.exp(-2)]])
    write_request(destination, r)
    with pytest.raises(ValueError, match="no completed"):
        read_result(destination)


def test_xyzin_rejects_corrupt_request_and_ambiguous_sections(tmp_path):
    p = tmp_path / "a.xyzin"
    p.write_text("1\nx\nH 0 0 0\n")
    write_request(p, request())
    p.write_text(p.read_text().replace('"pressures_Pa":[0]', '"pressures_Pa":[1]'))
    with pytest.raises(ValueError, match="identity"):
        read_request(p)
    p.write_text(p.read_text() + "\n#MASTER_EQUATION\n")
    with pytest.raises(ValueError, match="exactly one"):
        read_request(p)


def test_common_suite_cli_uses_xyzin_me_section(tmp_path, capsys):
    from matrix_cli.cli import main
    from matrix_core import tool_contract_readiness, tool_contract

    path = tmp_path / "network.xyzin"
    path.write_text("1\nnetwork reference\nH 0 0 0\n")
    write_request(path, request())
    assert tool_contract_readiness(path, "master-equation").ready
    assert tool_contract("kinetics").status == "single-reaction"
    assert tool_contract("kinetics").produced_sections == ("KINETICS",)
    assert main(["kinetics", "master-equation", str(path)], repo_root=tmp_path) == 0
    assert len(read_result(path)["rows"]) == 1
    assert "updated #MASTER_EQUATION" in capsys.readouterr().out
