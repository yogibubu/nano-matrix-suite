from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from matrix_core import build_workflow_plan, workflow_step
from matrix_gaussian import SemiDiagonalDeltaBVibResult
from matrix_morpheus import (
    CartesianCubicCorrectionResult,
    IsotopologueDeltaBVib,
    IsotopologueObservation,
    RotationalConstants,
    combine_isotopic_deltabvib_channels,
)
from matrix_trinity import (
    CurvilinearAlphaComponents,
    curvilinear_deltabvib_from_alpha,
    read_curvilinear_deltabvib_results,
)


def _curvilinear(label: str, substitutions: dict[int, int], shift: float = 0.0):
    components = CurvilinearAlphaComponents(
        metric_MHz=np.array([[2.0, 1.0, 0.4], [1.0, 0.6, 0.2]]),
        coriolis_MHz=np.array([[0.2, 0.1, 0.0], [0.1, 0.0, 0.0]]),
        potential_MHz=np.array([[0.8, 0.5, 0.2], [0.3, 0.2, 0.1]]) + shift,
    )
    return curvilinear_deltabvib_from_alpha(
        label,
        substitutions,
        (1200.0, 3400.0),
        components,
        representation="Ir",
        source="SONIC F2/F3 and curvilinear kinetic metric",
    )


def test_curvilinear_alpha_contract_and_roundtrip(tmp_path: Path):
    result = _curvilinear("parent", {})
    assert np.allclose(result.delta_MHz, (2.2, 1.2, 0.45))

    payload = {
        "schema": "matrix.morpheus.isotopic-deltavib.v2",
        "curvilinear": [
            {
                "schema": result.schema,
                "label": result.label,
                "substitutions": {},
                "frequencies_cm1": list(result.frequencies_cm1),
                "representation": result.representation,
                "source": result.source,
                "excluded_modes": [],
                "alpha_components_MHz": {
                    "metric": result.alpha.metric_MHz.tolist(),
                    "coriolis": result.alpha.coriolis_MHz.tolist(),
                    "potential": result.alpha.potential_MHz.tolist(),
                    "total": result.alpha.total_MHz.tolist(),
                },
                "delta_MHz": list(result.delta_MHz),
            }
        ],
    }
    path = tmp_path / "curvilinear.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    restored = read_curvilinear_deltabvib_results(path)
    assert len(restored) == 1
    assert restored[0].delta_MHz == result.delta_MHz


def test_morpheus_uses_curvilinear_and_keeps_cartesian_as_validation(tmp_path: Path):
    observations = (
        IsotopologueObservation("parent", RotationalConstants(10000.0, 5000.0, 4000.0)),
        IsotopologueObservation(
            "13C", RotationalConstants(9800.0, 4900.0, 3900.0), substitutions={1: 13}
        ),
    )
    curvilinear = (_curvilinear("parent", {}), _curvilinear("13C", {1: 13}, shift=0.02))
    cartesian_rows = tuple(
        IsotopologueDeltaBVib(
            label=row.label,
            substitutions=dict(row.substitutions),
            result=SemiDiagonalDeltaBVibResult(
                harmonic_MHz=(0.0, 0.0, 0.0),
                coriolis_MHz=(0.0, 0.0, 0.0),
                anharmonic_MHz=(0.0, 0.0, 0.0),
                total_MHz=tuple(value + 0.2 for value in row.delta_MHz),
                beq_MHz=(10000.0, 5000.0, 4000.0),
            ),
        )
        for row in curvilinear
    )
    cartesian = CartesianCubicCorrectionResult(
        gaussian_log=tmp_path / "parent.log",
        observations=observations,
        corrections=cartesian_rows,
    )
    output = tmp_path / "corrected.csv"
    report = tmp_path / "dual.json"
    result = combine_isotopic_deltabvib_channels(
        observations,
        curvilinear,
        cartesian=cartesian,
        comparison_tolerance_MHz=0.25,
        output_csv=output,
        report_json=report,
    )
    assert result.validation_passed
    assert result.observations[0].correction.as_tuple() == curvilinear[0].delta_MHz
    assert "curvilinear SONIC" in result.observations[0].correction.source
    assert output.is_file()
    serialized = json.loads(report.read_text(encoding="utf-8"))
    assert serialized["authoritative_channel"] == "curvilinear-sonic"
    assert serialized["cartesian_channel_role"] == "intensities-and-independent-validation"


def test_keymaker_morpheus_dag_waits_for_qm_sonic_and_experiment():
    plan = build_workflow_plan(
        "semiexperimental_refinement",
        objective="derive a semiexperimental structure from microwave data",
        project_id="morpheus-e2e",
    )
    step = workflow_step(plan, "morpheus_deltavib")
    assert set(step.depends_on) == {
        "qm_parent_anharm",
        "smith_l0_sonic",
        "morpheus_import_experiment",
    }
    assert "matrix.morpheus.isotopic_deltavib.v2" in step.produced_artifacts
    assert "matrix.trinity.vibrational-dual-representation.v1" in step.produced_artifacts


def test_final_structural_path_reports_input_r0_rs_and_rese_on_pics():
    from matrix_morpheus.report import (
        _latex_structural_path_pic_table,
        _structural_path_pic_table,
    )

    def parameter(value, sigma, initial):
        return SimpleNamespace(
            kind="bond",
            label="R(1,2)",
            atom_indices=(1, 2),
            atom_symbols=("O", "H"),
            value_angstrom=value,
            sigma_angstrom=sigma,
            initial_value_angstrom=initial,
            value_degree=None,
            sigma_degree=None,
            initial_value_degree=None,
            value=None,
            sigma=None,
            initial_value=None,
            unit="angstrom",
        )

    r0 = SimpleNamespace(geometry_parameters=(parameter(0.9612, 0.0018, 0.9700),))
    rese = SimpleNamespace(geometry_parameters=(parameter(0.9574, 0.0004, 0.9700),))
    html = _structural_path_pic_table(rese, r0)
    latex = _latex_structural_path_pic_table(rese, r0)
    assert all(token in html for token in ("Input", "r0", "sigma(r0)", "reSE", "0.9612", "0.9574"))
    assert "$r_0$" in latex
    assert "$r_e^{\\rm SE}$" in latex
    assert "0.0018" in latex and "0.0004" in latex
