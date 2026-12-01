from pathlib import Path
import json

import pytest

from matrix_oracle import (
    PEPTIDE_BUILD_SCHEMA,
    amino_acid_definitions,
    build_peptide,
    parse_peptide_sequence,
    query_amino_acid,
)
from matrix_switch import parse_smiles
from matrix_gui.keymaker_cli import run as run_keymaker_cli


ROOT = Path(__file__).resolve().parents[1]
LCB26 = ROOT / "data" / "lcb26"
GOLD = json.loads(
    (ROOT / "tests" / "gold" / "lcb26_peptide_protocol_v1.json").read_text()
)


def test_amino_acid_library_contains_exactly_the_standard_twenty() -> None:
    definitions = amino_acid_definitions(LCB26)

    assert len(definitions) == 20
    assert {item.one_letter for item in definitions} == set("ACDEFGHIKLMNPQRSTVWY")
    assert query_amino_acid(LCB26, "W").three_letter == "TRP"
    assert query_amino_acid(LCB26, "proline").one_letter == "P"
    assert [item.three_letter for item in parse_peptide_sequence("Gly-Pro", LCB26)] == [
        "GLY",
        "PRO",
    ]
    for item in definitions:
        assert parse_smiles(item.monomer_smiles).atoms


def test_noncanonical_catalog_keeps_only_aib_and_acc3_conformer_families() -> None:
    from matrix_oracle import LCB26ExploitationCatalog

    choices = LCB26ExploitationCatalog(LCB26).choices("noncanonical_amino_acids")
    assert [(item["three_letter"], item["conformers"]) for item in choices] == [
        ("AIB", ["I", "II", "III"]),
        ("ACC3", ["I", "II", "III"]),
    ]
    assert [item["source_identifier"] for item in choices[0]["artifacts"]] == [
        "aib1", "aib2_nonplanar", "aib3_nonplanar"
    ]
    assert [item["source_identifier"] for item in choices[1]["artifacts"]] == [
        "cyclo1", "cyclo2", "cyclo3"
    ]


def test_carbonyl_catalog_excludes_unsaturated_chain_false_positives() -> None:
    from matrix_oracle import LCB26ExploitationCatalog

    names = [item["name"].lower() for item in LCB26ExploitationCatalog(LCB26).choices("carbonyls_acids")]
    assert "acetylene" not in names
    assert "phenylacetylene" not in names
    assert "acetone" in names
    assert "benzoic acid" in names


def test_all_twenty_amino_acids_build_as_valid_oracle_structures(
    tmp_path: Path,
) -> None:
    for item in amino_acid_definitions(LCB26):
        result = build_peptide(
            item.one_letter,
            tmp_path / f"{item.three_letter}.xyz",
            lcb26_root=LCB26,
        )
        assert result.schema == PEPTIDE_BUILD_SCHEMA
        assert Path(result.output_xyz).is_file()
        assert Path(result.output_xyzin).is_file()
        assert result.constrained_backbone_torsions[-1]["label"] == ("psi_terminal_carbonyl")


def test_glycine_dipeptide_uses_both_lcb26_peptide_linkage_donors(
    tmp_path: Path,
) -> None:
    result = build_peptide(
        "GG",
        tmp_path / "gg.xyz",
        lcb26_root=LCB26,
        conformation="fully_extended",
    )

    assert "LCB26:L2:ac-gly-nh2-c5" in result.lcb26_sources
    assert "LCB26:L2:ac-gly-nh2-c7" in result.lcb26_sources
    assert all(
        abs(float(row["periodic_error_degrees"])) < 1.0e-8
        for row in result.constrained_backbone_torsions
        if str(row["status"]).startswith("SET")
    )


def test_proline_presets_preserve_the_ring_and_use_allowed_phi(
    tmp_path: Path,
) -> None:
    result = build_peptide(
        "AP",
        tmp_path / "capped-ap.xyz",
        lcb26_root=LCB26,
        n_terminus="acetyl",
        c_terminus="n_methylamide",
        conformation="fully_extended",
    )

    phi = next(
        row
        for row in result.constrained_backbone_torsions
        if row["residue_position"] == 2 and row["label"] == "phi"
    )
    assert phi["target_degrees"] == pytest.approx(-75.0)
    assert phi["actual_degrees"] == pytest.approx(-75.0, abs=1.0e-8)
    assert phi["status"] == "SET_UPSTREAM_RING_SAFE"


def test_terminal_proline_and_explicit_microstates_are_supported(
    tmp_path: Path,
) -> None:
    terminal_proline = build_peptide(
        "WGP",
        tmp_path / "wgp.xyz",
        lcb26_root=LCB26,
        c_terminus="amide",
        conformation="polyproline_ii",
    )
    charged = build_peptide(
        "DK",
        tmp_path / "dk.xyz",
        lcb26_root=LCB26,
        n_terminus="ammonium",
        c_terminus="carboxylate",
        residue_states={1: "anion", 2: "cation"},
        conformation="beta_antiparallel",
    )

    assert terminal_proline.constrained_backbone_torsions[-1]["label"] == ("psi_terminal_carbonyl")
    assert terminal_proline.constrained_backbone_torsions[-1][
        "periodic_error_degrees"
    ] == pytest.approx(0.0, abs=1.0e-8)
    assert charged.charge == 0
    assert charged.residue_states == ("anion", "cation")


@pytest.mark.parametrize(
    ("sequence", "conformation"),
    tuple(
        (case["sequence"], case["conformation"])
        for case in GOLD["polypeptide_cases"]
    ),
)
def test_polypeptide_sequences_use_the_sequential_lcb26_protocol(
    tmp_path: Path,
    sequence: str,
    conformation: str,
) -> None:
    result = build_peptide(
        sequence,
        tmp_path / f"{sequence}.xyz",
        lcb26_root=LCB26,
        conformation=conformation,
    )

    assert result.sequence_one_letter == sequence
    assert len(result.backbone) == len(sequence)
    assert all(
        abs(float(row["periodic_error_degrees"])) < 1.0e-8
        for row in result.constrained_backbone_torsions
        if str(row["status"]).startswith("SET")
    )
    report = json.loads(Path(result.report).read_text())
    for key, expected in GOLD["invariants"].items():
        assert report["protocol"][key] == expected


def test_keymaker_cli_delegates_polypeptide_construction_to_oracle(
    tmp_path: Path,
    capsys,
) -> None:
    output = tmp_path / "keymaker-gg.xyz"

    status = run_keymaker_cli(
        [
            "--build-peptide",
            "--peptide-sequence",
            "GG",
            "--peptide-lcb26-root",
            str(LCB26),
            "--peptide-output",
            str(output),
        ]
    )

    assert status == 0
    assert output.is_file()
    assert str(output) in capsys.readouterr().out


def test_keymaker_web_menu_delegates_polypeptide_construction(
    tmp_path: Path,
) -> None:
    from matrix_gui.web_app import KeymakerApplicationState

    state = KeymakerApplicationState(tmp_path)
    snapshot = state.run_build_peptide(
        {
            "root": str(LCB26),
            "sequence": "Ala-Gly-Pro",
            "conformation": "polyproline_ii",
            "c_terminus": "amide",
        }
    )

    assert snapshot["peptide"]["sequence_one_letter"] == "AGP"
    assert Path(snapshot["peptide"]["output_xyz"]).is_file()
