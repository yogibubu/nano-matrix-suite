import json
from pathlib import Path


def test_water_reference_preparation_is_pcs2_with_matching_population(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools/benchmarks"))
    import qualify_water_l1_architect as pilot

    pilot.prepare(tmp_path)
    request = json.loads((tmp_path / "request.json").read_text())
    population = json.loads((tmp_path / "population.json").read_text())
    assert request["geometry_sha256"] == population["geometry_sha256"]
    assert request["geometry_filename"] == "water_pcs2.xyz"
    assert request["expected_spherical_basis_functions"] == 62
    text = (tmp_path / "h2o_l1.gjf").read_text()
    assert "MP2(FC)/Gen" in text and "Freq=NoRaman" in text
    assert "%nprocshared=1" in text and "5D 7F" in text
    assert "Opt" not in text
    assert "SE geometry" not in text


def test_may_basis_render_preserves_each_nonzero_contraction(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools/benchmarks"))
    import qualify_water_l1_architect as pilot

    basis = json.loads((root / "packages/matrix-link/src/matrix_link/data/basis/may-cc-pVTZ.json").read_text())
    rendered, _ = pilot.gaussian_basis(basis)
    assert rendered.count("****") == 2
    expected = []
    for element in ("1", "8"):
        for shell in basis["elements"][element]["electron_shells"]:
            for contraction in shell["coefficients"]:
                expected.extend((e, c) for e, c in zip(shell["exponents"], contraction, strict=True) if float(c) != 0.)
    actual = [tuple(line.split()) for line in rendered.splitlines() if line.startswith(" ")]
    assert actual == expected
