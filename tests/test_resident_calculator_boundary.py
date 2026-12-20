from __future__ import annotations

import numpy as np
from pathlib import Path
import pytest
from matrix_architect import load_complete_gfnff_model
from matrix_link.matrix_gfn2_backend import matrix_gfn2_available

from matrix_link import (
    CANDIDATE_RESIDENT_CALCULATORS,
    PRODUCTION_RESIDENT_CALCULATORS,
    create_resident_calculator,
    resident_calculator_identity,
)


def test_resident_calculator_registry_has_one_production_identity_per_model() -> None:
    assert PRODUCTION_RESIDENT_CALCULATORS == ("matrix_gfn2", "gfnff")
    assert CANDIDATE_RESIDENT_CALCULATORS == ()
    gfn2 = resident_calculator_identity("GFN2-xTB")
    assert gfn2.name == "matrix_gfn2"
    assert gfn2.owner == "MATRIX/LINK"
    native = resident_calculator_identity("GFN-FF")
    assert native.name == "gfnff"
    assert native.engine == "matrix_gfnff"
    assert native.owner == "ARCHITECT/LINK"
    assert native.reference_only is False
    assert resident_calculator_identity("libxtb-reference").reference_only is True


def test_matrix_gfn2_cutover_has_a_working_resident_session() -> None:
    candidate = resident_calculator_identity("matrix-gfn2")
    assert candidate.owner == "MATRIX/LINK"
    session = create_resident_calculator(
        "matrix-gfn2", ("H", "H"), np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 0.74)))
    )
    assert session.evaluate(
        np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 0.74)))
    ).gradient_hartree_per_bohr.shape == (6,)


def test_link_resident_passes_alpb_solvent_to_native_calculator() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_link.scan import QMScanBackend

    xyz = np.array(
        [[0.0, 0.0, -0.06210553594663],
         [0.76277119791855, 0.0, 0.53533676484968],
         [-0.76277120576058, 0.0, 0.53533677109695]]
    )
    backend = QMScanBackend(
        name="matrix-gfn2", method="MATRIX-GFN2",
        matrix_gfn2_alpb_solvent="MeThAnOl",
    )
    assert backend.matrix_gfn2_alpb_solvent == "methanol"
    session = create_resident_calculator(
        "matrix-gfn2", ("O", "H", "H"), xyz,
        alpb_solvent=backend.matrix_gfn2_alpb_solvent,
    )
    direct = GFN2Calculator(
        ("O", "H", "H"), charge=0, multiplicity=1,
        alpb_solvent="methanol",
    ).evaluate(xyz, compute_bond_orders=False)
    linked = session.evaluate(xyz)
    assert linked.energy_hartree == pytest.approx(direct.energy_hartree, abs=1.0e-10)
    assert np.max(np.abs(
        linked.gradient_hartree_per_bohr.reshape(3, 3)
        - direct.gradient_hartree_per_bohr
    )) < 1.0e-9
    with pytest.raises(ValueError, match="same model"):
        session.restart_from(create_resident_calculator(
            "matrix-gfn2", ("O", "H", "H"), xyz,
        ))
    with pytest.raises(ValueError, match="only by MATRIX-GFN2"):
        QMScanBackend(name="gaussian", matrix_gfn2_alpb_solvent="methanol")


def test_reference_gfnff_cannot_be_selected_as_a_production_calculator() -> None:
    with pytest.raises(ValueError, match="parity audits"):
        create_resident_calculator(
            "gfnff-reference",
            ("H",),
            np.zeros((1, 3)),
        )


def test_native_gfnff_requires_an_architect_artifact() -> None:
    with pytest.raises(ValueError, match="force_field=.*ARCHITECT"):
        create_resident_calculator("gfnff", ("H",), np.zeros((1, 3)))


def test_matrix_gfn2_is_the_canonical_autonomous_build() -> None:
    assert matrix_gfn2_available()


def test_matrix_link_core_install_does_not_require_matrix_xtb() -> None:
    pyproject = (
        Path(__file__).resolve().parents[1] / "packages" / "matrix-link" / "pyproject.toml"
    ).read_text(encoding="utf-8")
    core_dependencies = pyproject.split("[project.optional-dependencies]", 1)[0]

    assert "matrix-xtb" not in core_dependencies
    assert "tblite" not in core_dependencies.casefold()
    version = (Path(__file__).resolve().parents[1] / "VERSION").read_text(encoding="utf-8").strip()
    assert f'"matrix-gfn2=={version}"' in core_dependencies


def test_architect_loader_rejects_partial_gfnff_artifacts(tmp_path) -> None:
    artifact = tmp_path / "partial-gfnff.json"
    artifact.write_text(
        '{"gfnff_migration":{"schema":"matrix.architect.gfnff_migration.v1",'
        '"calculator_ready":false,"missing_term_families":["eeq"]}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete: eeq"):
        load_complete_gfnff_model(artifact)
