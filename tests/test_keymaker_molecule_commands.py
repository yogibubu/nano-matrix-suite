from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import pytest

from matrix_gui import molecule_commands
from matrix_gui.keymaker_workspace import KeymakerWorkspace
from matrix_gui.web_app import KeymakerApplicationState
from matrix_switch import names as switch_names


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def test_name_to_smiles_uses_switch_resident_catalog_for_italian_alias(tmp_path):
    result = molecule_commands.resolve_name_to_smiles(
        "uracile",
        cache_path=tmp_path / "names.json",
    )

    assert result.smiles == "O=C1NC=CC(=O)N1"
    assert result.cid is None
    assert result.source == "MATRIX_RESIDENT"


def test_name_to_smiles_uses_switch_remote_cache_with_provenance(tmp_path, monkeypatch):
    observed = []
    payload = {
        "PropertyTable": {
            "Properties": [
                {
                    "CID": 2519,
                    "SMILES": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
                }
            ]
        }
    }

    def fake_urlopen(request, timeout):
        observed.append((request.full_url, timeout))
        return _Response(json.dumps(payload).encode())

    monkeypatch.setattr(switch_names, "urlopen", fake_urlopen)
    cache = tmp_path / "names.json"
    result = molecule_commands.resolve_name_to_smiles("caffeine", cache_path=cache)

    assert result.cid == 2519
    assert result.smiles == "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    assert "/name/caffeine/property/" in observed[0][0]

    monkeypatch.setattr(
        switch_names,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("cache not used")),
    )
    assert molecule_commands.resolve_name_to_smiles(
        "CAFFEINE", cache_path=cache
    ) == result.__class__(
        query="CAFFEINE",
        smiles=result.smiles,
        cid=result.cid,
        title="CAFFEINE",
        iupac_name=result.iupac_name,
        source=result.source,
    )


def test_keymaker_name_command_does_not_advance_project_interview(tmp_path, monkeypatch):
    monkeypatch.setattr(
        molecule_commands,
        "resolve_name_to_smiles",
        lambda name: molecule_commands.NameResolution(
            query=name,
            smiles="O=c1cc[nH]c(=O)[nH]1",
            cid=1174,
            title="Uracil",
        ),
    )
    result = molecule_commands.handle_molecule_command(
        "costruisci lo SMILES dal nome uracile",
        workspace=tmp_path,
        locale="it",
    )

    assert result is not None
    assert result.kind == "name-smiles"
    assert "PubChem CID 1174" in result.text
    assert "O=c1cc[nH]c(=O)[nH]1" in result.text


def test_smiles_to_avogadro_preserves_reproducible_inputs(tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(
        molecule_commands,
        "avogadro_command",
        lambda path: ("avogadro-test", str(path)),
    )
    monkeypatch.setattr(
        molecule_commands.subprocess,
        "Popen",
        lambda command: launched.append(tuple(command)),
    )

    result = molecule_commands.handle_molecule_command(
        "mostra in Avogadro SMILES CC(=O)O",
        workspace=tmp_path,
        locale="it",
    )

    assert result is not None
    assert result.kind == "avogadro-smiles"
    smi_path, xyz_path = result.artifacts
    assert smi_path.read_text(encoding="utf-8").startswith("CC(=O)O ")
    assert int(xyz_path.read_text(encoding="utf-8").splitlines()[0]) == 8
    assert launched == [("avogadro-test", str(xyz_path))]
    assert "MATRIX SWITCH" not in smi_path.read_text(encoding="utf-8")


def test_molecule_capability_requests_return_examples_instead_of_errors(tmp_path):
    name_help = molecule_commands.handle_molecule_command(
        "vorrei che costruisse uno SMILES dando il nome di una molecola",
        workspace=tmp_path,
        locale="it",
    )
    viewer_help = molecule_commands.handle_molecule_command(
        "fammi vedere la molecola con Avogadro fornendo uno SMILES",
        workspace=tmp_path,
        locale="it",
    )

    assert name_help is not None and name_help.kind == "name-smiles-help"
    assert "uracile" in name_help.text
    assert viewer_help is not None and viewer_help.kind == "avogadro-smiles-help"
    assert "CC(=O)O" in viewer_help.text


@pytest.mark.parametrize(
    "query",
    (
        "dammi lo SMILES della glicina",
        "qual è lo SMILES di glicina?",
        "SMILES per glicina",
    ),
)
def test_name_to_smiles_accepts_natural_short_requests(tmp_path, query):
    result = molecule_commands.handle_molecule_command(
        query,
        workspace=tmp_path,
        locale="it",
    )

    assert result is not None
    assert result.kind == "name-smiles"
    assert result.context["name"] == "glicina"
    assert result.context["smiles"] == "NCC(=O)O"


def test_keymaker_keeps_name_resolution_as_reusable_molecular_context(tmp_path):
    state = KeymakerApplicationState(tmp_path)

    resolved = state.answer("costruisci lo SMILES dal nome uracile")

    molecule = resolved["context"]["molecule"]
    assert molecule["name"] == "uracile"
    assert molecule["smiles"] == "O=C1NC=CC(=O)N1"
    actions = {item["key"] for item in resolved["context"]["actions"]}
    assert {
        "molecule.depict2d",
        "molecule.build3d",
        "molecule.avogadro",
        "tool.oracle",
        "navigate.modules",
    } <= actions
    assert resolved["stage"] == "objective"


def test_keymaker_context_supports_2d_then_3d_without_restarting(tmp_path):
    state = KeymakerApplicationState(tmp_path)
    state.answer("costruisci lo SMILES dal nome uracile")

    depicted = state.perform_context_action({"action": "molecule.depict2d"})
    assert "<svg" in depicted["context"]["molecule"]["depiction_svg"]
    built = state.perform_context_action({"action": "molecule.build3d"})
    molecule = built["context"]["molecule"]

    assert Path(molecule["smi_path"]).is_file()
    assert Path(molecule["xyz_path"]).is_file()
    assert Path(molecule["svg_path"]).is_file()
    assert built["context"]["notice"].startswith("Geometria 3D")
    readiness = {item["key"]: item["ready"] for item in built["modules"]}
    assert readiness["oracle"]
    assert not readiness["apoc"]


def test_keymaker_avogadro_converts_enriched_xyzin_to_clean_xyz(tmp_path, monkeypatch):
    launched = []
    source = tmp_path / "geometry-l1.xyzin"
    source.write_text(
        "1\nMATRIX enriched geometry\nH 0 0 0\n"
        "#TOPOLOGY\nSCHEMA oracle.xyz.topology.v1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "matrix_gui.keymaker_workspace.subprocess.Popen",
        lambda command: launched.append(tuple(command)),
    )
    monkeypatch.setattr(
        "matrix_gui.molecule_viewer.avogadro_command",
        lambda target: ("avogadro-test", str(target)),
    )
    workspace = KeymakerWorkspace(tmp_path)
    workspace.molecule = {
        "kind": "molecule",
        "name": "hydrogen",
        "smiles": "[H]",
        "xyz_path": str(source),
    }

    snapshot = workspace.perform("molecule.avogadro", locale="en")

    opened = Path(launched[0][-1])
    assert opened.suffix == ".xyz"
    assert opened != source
    assert "#TOPOLOGY" not in opened.read_text(encoding="utf-8")
    assert snapshot["molecule"]["avogadro_path"] == str(opened)


def test_keymaker_routes_current_geometry_to_registered_matrix_gui(tmp_path, monkeypatch):
    launched = []
    workspace = KeymakerWorkspace(tmp_path)
    workspace.consume(
        molecule_commands.MoleculeCommandResult(
            "glycine",
            "name-smiles",
            context={
                "kind": "molecule",
                "name": "glicina",
                "smiles": "NCC(=O)O",
            },
        )
    )
    workspace.perform("molecule.build3d", locale="it")
    monkeypatch.setattr(
        "matrix_gui.keymaker_workspace.subprocess.Popen",
        lambda command: launched.append(tuple(command)),
    )

    workspace.perform("tool.oracle", locale="it")

    assert launched
    assert launched[0][0:4] == (sys.executable, "-m", "matrix_gui", "oracle")
    assert workspace.molecule["xyz_path"] in launched[0]
