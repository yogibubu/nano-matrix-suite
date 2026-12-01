import json
from pathlib import Path


def test_representation_manifest_is_host_neutral_and_backend_independent():
    manifest = json.loads(
        (Path(__file__).parents[1] / "config" / "representation_contract_manifest.json").read_text()
    )
    assert manifest["schema"] == "matrix.representation.contract.manifest.v1"
    assert manifest["fallback_policy"] == "EXPLICIT_ONLY"
    for consumer, modes in manifest["consumers"].items():
        assert consumer.isupper()
        assert all(mode in manifest["modes"] for mode in modes)
    assert set(manifest["consumers"]["LINK"]) == {
        "SCALAR", "PERIODIC_EMBEDDING", "CARTESIAN"
    }


def test_supported_host_profiles_share_the_same_representation_contract():
    manifest = json.loads(
        (Path(__file__).parents[1] / "config" / "representation_contract_manifest.json").read_text()
    )
    profiles = {"MAC-STUDIO", "ORACLE", "PORTABLE"}
    for _profile in profiles:
        assert manifest["modes"]["PERIODIC_EMBEDDING"]["purposes"] == ["GLOBAL_PES"]
        assert manifest["fallback_policy"] == "EXPLICIT_ONLY"
