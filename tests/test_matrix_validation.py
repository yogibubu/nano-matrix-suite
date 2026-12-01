from __future__ import annotations

import pytest

from matrix_chem import MATRIX_XYZ_VALIDATION_SCHEMA, write_validation_section
from matrix_chem.validation import _singleton_element_is_supported
from matrix_core import section_content


@pytest.mark.parametrize("symbol", ("H", "Li", "Mg", "F", "Cl", "He", "Ne"))
def test_supported_singleton_elements_follow_periodic_groups(symbol):
    assert _singleton_element_is_supported(symbol)


@pytest.mark.parametrize("symbol", ("C", "N", "O", "S", "Fe"))
def test_unsupported_singleton_elements_remain_invalid(symbol):
    assert not _singleton_element_is_supported(symbol)


def test_validation_section_passes_after_required_sections(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "2",
                "h2",
                "H 0 0 0",
                "H 0 0 1",
                "",
                "#SYMMETRY",
                "SCHEMA oracle.xyz.symmetry.v1",
                "POINT_GROUP C1",
                "",
                "#TOPOLOGY",
                "SCHEMA oracle.xyz.topology.v1",
                "INDEXING ATOMS=ONE_BASED",
                "[BONDS]",
                "1 2",
                "[BOND_ORDERS]",
                "1 2 1.0",
                "[RINGS]",
                "NONE",
                "",
                "#SYNTHONS",
                "SCHEMA oracle.xyz.synthons.v1",
                "INDEXING ATOMS=ONE_BASED",
                "",
                "#GIC",
                "SCHEMA oracle.xyz.gic.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = write_validation_section(path)
    lines = path.read_text(encoding="utf-8").splitlines()

    assert result.status == "PASS"
    validation = section_content(lines, "VALIDATION")
    assert validation[0] == f"SCHEMA {MATRIX_XYZ_VALIDATION_SCHEMA}"
    assert "STATUS PASS" in validation
    assert section_content(lines, "GIC")[0] == "SCHEMA oracle.xyz.gic.v1"


def test_validation_section_fails_when_topology_is_missing(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0 0 0",
                "",
                "#SYMMETRY",
                "SCHEMA oracle.xyz.symmetry.v1",
                "",
                "#SYNTHONS",
                "SCHEMA oracle.xyz.synthons.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = write_validation_section(path)
    validation = section_content(path.read_text(encoding="utf-8").splitlines(), "VALIDATION")

    assert result.status == "FAIL"
    assert "STATUS FAIL" in validation
    assert any("MISSING_TOPOLOGY" in line for line in validation)


def test_validation_section_fails_when_topology_lacks_bond_order(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "2",
                "h2",
                "H 0 0 0",
                "H 0 0 1",
                "",
                "#SYMMETRY",
                "SCHEMA oracle.xyz.symmetry.v1",
                "",
                "#TOPOLOGY",
                "SCHEMA matrix.xyz.topology.v1",
                "INDEXING ATOMS=ONE_BASED",
                "[BONDS]",
                "1 2",
                "[BOND_ORDERS]",
                "NONE",
                "",
                "#SYNTHONS",
                "SCHEMA matrix.xyz.synthons.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = write_validation_section(path)
    validation = section_content(path.read_text(encoding="utf-8").splitlines(), "VALIDATION")

    assert result.status == "FAIL"
    assert any("MISSING_BOND_ORDERS" in line for line in validation)


def test_validation_section_checks_fragment_atom_coverage(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "3",
                "h3 fragment coverage",
                "H 0 0 0",
                "H 0 0 1",
                "H 0 0 2",
                "",
                "#SYMMETRY",
                "SCHEMA oracle.xyz.symmetry.v1",
                "",
                "#TOPOLOGY",
                "SCHEMA matrix.xyz.topology.v1",
                "INDEXING ATOMS=ONE_BASED",
                "[BONDS]",
                "1 2",
                "2 3",
                "[BOND_ORDERS]",
                "1 2 1.0",
                "2 3 1.0",
                "[RINGS]",
                "NONE",
                "",
                "#SYNTHONS",
                "SCHEMA matrix.xyz.synthons.v1",
                "",
                "#FRAGMENTS",
                "SCHEMA matrix.xyz.fragments.v1",
                "INDEXING ATOMS=ONE_BASED",
                "[FRAGMENTS]",
                "F001 LABEL=frag ATOMS=1,2 CENTER=0,0,0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = write_validation_section(path)
    validation = section_content(path.read_text(encoding="utf-8").splitlines(), "VALIDATION")

    assert result.status == "FAIL"
    assert any("INCOMPLETE_FRAGMENT_COVERAGE" in line for line in validation)


def test_isolated_hydrogen_requires_complete_singleton_fragment(tmp_path):
    path = tmp_path / "dissociative_h.xyz"
    common = [
        "3",
        "dissociative hydrogen",
        "C 0 0 0",
        "H 1.08 0 0",
        "H 4.00 0 0",
        "",
        "#SYMMETRY",
        "SCHEMA oracle.xyz.symmetry.v1",
        "POINT_GROUP C1",
        "",
        "#TOPOLOGY",
        "SCHEMA oracle.xyz.topology.v1",
        "INDEXING ATOMS=ONE_BASED",
        "[BONDS]",
        "1 2",
        "[BOND_ORDERS]",
        "1 2 1.0",
        "[RINGS]",
        "NONE",
        "",
        "#SYNTHONS",
        "SCHEMA oracle.xyz.synthons.v1",
        "INDEXING ATOMS=ONE_BASED",
    ]
    path.write_text("\n".join(common) + "\n", encoding="utf-8")
    rejected = write_validation_section(path)

    assert rejected.status == "FAIL"
    assert any(message.code == "ISOLATED_TOPOLOGY_ATOMS" for message in rejected.messages)

    path.write_text(
        "\n".join(
            common
            + [
                "",
                "#FRAGMENTS",
                "SCHEMA matrix.xyz.fragments.v1",
                "STATUS BUILT",
                "INDEXING ATOMS=ONE_BASED",
                "[FRAGMENTS]",
                "F001 LABEL=bound SIZE=2 ATOMS=1,2",
                "F002 LABEL=isolated_h SIZE=1 ATOMS=3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    accepted = write_validation_section(path)

    assert accepted.status == "PASS"


def test_isolated_halogen_requires_complete_singleton_fragment(tmp_path):
    path = tmp_path / "dissociative_halogen.xyz"
    path.write_text(
        "\n".join(
            [
                "3",
                "dissociative halogen",
                "C 0 0 0",
                "H 1.08 0 0",
                "Cl 4.00 0 0",
                "",
                "#SYMMETRY",
                "SCHEMA oracle.xyz.symmetry.v1",
                "POINT_GROUP C1",
                "",
                "#TOPOLOGY",
                "SCHEMA oracle.xyz.topology.v1",
                "INDEXING ATOMS=ONE_BASED",
                "[BONDS]",
                "1 2",
                "[BOND_ORDERS]",
                "1 2 1.0",
                "[RINGS]",
                "NONE",
                "",
                "#SYNTHONS",
                "SCHEMA oracle.xyz.synthons.v1",
                "INDEXING ATOMS=ONE_BASED",
                "",
                "#FRAGMENTS",
                "SCHEMA matrix.xyz.fragments.v1",
                "STATUS BUILT",
                "INDEXING ATOMS=ONE_BASED",
                "[FRAGMENTS]",
                "F001 LABEL=bound SIZE=2 ATOMS=1,2",
                "F002 LABEL=isolated_cl SIZE=1 ATOMS=3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    accepted = write_validation_section(path)

    assert accepted.status == "PASS"

    path.write_text(
        path.read_text(encoding="utf-8").replace("Cl 4.00 0 0", "O 4.00 0 0"),
        encoding="utf-8",
    )
    accepted_oxygen = write_validation_section(path)

    assert accepted_oxygen.status == "PASS"
