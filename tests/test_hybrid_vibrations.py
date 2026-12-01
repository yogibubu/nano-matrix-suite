from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import read_geometry
from matrix_core import (
    ScientificValidationError,
    build_workflow_plan,
    ensure_workspace,
    write_workflow_plan,
)
from matrix_core.cli import main as matrix_main
from matrix_gaussian import (
    gaussian_mode_selection_card,
    read_gaussian_fchk,
    read_gaussian_fchk_geometry,
    read_gaussian_fundamentals,
    write_gaussian_select_anharmonic_input,
)
from matrix_vpt2_vci import (
    PathModeSelectionSettings,
    VariationalBand,
    assemble_hybrid_spectrum,
    select_path_mode_block,
)
from matrix_gui.hybrid_anharmonic import (
    HybridAnharmonicSettings,
    HybridAnharmonicWorkflow,
)


def _cartesian_modes(count: int = 5) -> np.ndarray:
    modes = np.zeros((count, 9), dtype=float)
    for index in range(count):
        modes[index, index] = 1.0
    return modes


def _water_path_pair(tmp_path: Path) -> tuple[Path, Path, Path]:
    fchk_path = Path(__file__).parent / "fixtures" / "gf" / "h2o.fchk"
    fchk = read_gaussian_fchk(fchk_path)
    reference = read_gaussian_fchk_geometry(fchk_path)
    modes = np.asarray(fchk.normal_modes).reshape((len(fchk.harmonic_frequencies_cm), -1))
    displacement = modes[0].reshape(reference.coordinates_angstrom.shape)
    displacement /= np.linalg.norm(displacement)
    paths: list[Path] = []
    for label, sign in (("lower", -1.0), ("upper", 1.0)):
        path = tmp_path / f"{label}.xyz"
        geometry = reference.coordinates_angstrom + sign * 0.04 * displacement
        lines = [str(reference.natoms), label]
        lines.extend(
            f"{atom} {x:.12f} {y:.12f} {z:.12f}"
            for atom, (x, y, z) in zip(reference.atoms, geometry)
        )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert read_geometry(path).atoms == reference.atoms
        paths.append(path)
    return fchk_path, paths[0], paths[1]


def test_selects_a_rotated_multidimensional_path_subspace():
    modes = _cartesian_modes()
    tangents = np.asarray(
        (
            (2**-0.5, 2**-0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (2**-0.5, -(2**-0.5), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        )
    )

    selection = select_path_mode_block(modes, tangents, np.ones(3))

    assert selection.path_mode_indices == (1, 2)
    assert selection.active_mode_indices == (3, 4, 5)
    assert selection.principal_overlaps == pytest.approx((1.0, 1.0))
    assert selection.maximum_active_projection == pytest.approx(0.0)


def test_rejects_an_ambiguous_path_assignment():
    modes = _cartesian_modes(3)
    tangent = np.asarray((1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    with pytest.raises(ScientificValidationError, match="ambiguous"):
        select_path_mode_block(
            modes,
            tangent,
            np.ones(3),
            settings=PathModeSelectionSettings(
                minimum_principal_overlap=0.60,
                minimum_projection_gap=0.10,
                maximum_active_projection=0.60,
            ),
        )


def test_rejects_provider_modes_that_are_not_mass_orthogonal():
    modes = _cartesian_modes(3)
    modes[1] = modes[0] + 0.1 * modes[1]
    with pytest.raises(ScientificValidationError, match="not orthogonal"):
        select_path_mode_block(
            modes,
            np.asarray((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            np.ones(3),
        )


def test_hybrid_assembly_requires_every_and_only_transverse_mode():
    selection = select_path_mode_block(
        _cartesian_modes(3),
        np.asarray((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        np.ones(3),
    )
    spectrum = assemble_hybrid_spectrum(
        (100.0, 200.0, 300.0),
        {2: 190.0, 3: 285.0},
        selection,
        (VariationalBand("path fundamental", 75.0),),
    )
    assert [band.mode_index for band in spectrum.ordinary_modes] == [2, 3]
    assert spectrum.variational_bands[0].transition_cm == pytest.approx(75.0)

    with pytest.raises(ScientificValidationError, match="excluded path modes"):
        assemble_hybrid_spectrum(
            (100.0, 200.0, 300.0),
            {1: 90.0, 2: 190.0, 3: 285.0},
            selection,
            (),
        )


def test_gaussian_selective_anharmonic_adapter_round_trip(tmp_path: Path):
    assert gaussian_mode_selection_card((2, 3, 5, 6, 7), 8) == "Modes=2-3,5-7"
    output = write_gaussian_select_anharmonic_input(
        tmp_path / "select.gjf",
        checkpoint="state.chk",
        route="TDA=(NStates=3,Root=2) B3LYP/6-31+G(d)",
        active_mode_indices=(2, 3),
        mode_count=3,
        processors=4,
        memory="8GB",
    )
    text = output.read_text(encoding="utf-8")
    assert "Freq=(Anharmonic,SelectAnharmonicModes)" in text
    assert "Modes=2-3" in text
    with pytest.raises(ValueError, match="adapter-owned"):
        write_gaussian_select_anharmonic_input(
            tmp_path / "bad.gjf",
            checkpoint="state.chk",
            route="B3LYP/6-31G(d) Freq",
            active_mode_indices=(2,),
            mode_count=3,
        )

    log = tmp_path / "select.log"
    log.write_text(
        """ Fundamental Bands

 Mode      Status      E(harm)   E(anharm)
 3(1)      inactive     100.000   100.000
 2(1)      active       200.000   190.000
 1(1)      active       300.000   285.000
 Overtones
""",
        encoding="utf-8",
    )
    rows = read_gaussian_fundamentals(log, (100.0, 200.0, 300.0))
    assert [(row.internal_mode_index, row.status) for row in rows] == [
        (1, "inactive"),
        (2, "active"),
        (3, "active"),
    ]


def test_general_cli_partitions_a_real_fchk_without_case_specific_code(
    tmp_path: Path, capsys
):
    fchk_path, lower, upper = _water_path_pair(tmp_path)
    report = tmp_path / "partition.json"

    assert matrix_main(
        [
            "hybrid-vibrations",
            "--fchk",
            str(fchk_path),
            "--path-pair",
            str(lower),
            str(upper),
            "--report",
            str(report),
        ]
    ) == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["schema"] == "matrix.trinity.hybrid-vibrations.v1"
    assert payload["status"] == "partitioned"
    assert payload["selection"]["path_mode_indices"] == [1]
    assert "path_mode_indices" in capsys.readouterr().out


def test_keymaker_runs_and_persists_the_general_hybrid_partition(tmp_path: Path):
    fchk, lower, upper = _water_path_pair(tmp_path)
    workspace = ensure_workspace(tmp_path / "keymaker-project")
    write_workflow_plan(
        build_workflow_plan(
            "hybrid_anharmonic_spectroscopy",
            objective="Partition a large-amplitude vibrational path",
            project_id="water-hybrid",
        ),
        workspace,
    )
    workflow = HybridAnharmonicWorkflow(workspace.root)
    try:
        workflow.start(
            HybridAnharmonicSettings(
                fchk=str(fchk),
                path_pairs=((str(lower), str(upper)),),
            )
        )
        state = workflow.wait(timeout=30.0)
    finally:
        workflow.close()

    assert state.phase == "partitioned"
    report = json.loads(Path(state.report).read_text(encoding="utf-8"))
    assert report["selection"]["path_mode_indices"] == [1]
    saved = json.loads(
        (workspace.state / "hybrid-anharmonic.json").read_text(encoding="utf-8")
    )
    assert saved["schema"] == "matrix.keymaker.hybrid-anharmonic.v1"
    assert saved["active_job_id"] == ""
