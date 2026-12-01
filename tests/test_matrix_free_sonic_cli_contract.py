from __future__ import annotations

from pathlib import Path

import numpy as np

from matrix_link import GeometryEvaluationService, OptimizerSettings, coordinate_model_from_xyzin


def test_explicit_matrix_free_minimum_does_not_depend_on_system_size(tmp_path: Path) -> None:
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        """3
water
O  0.000000000  0.000000000  0.000000000
H  0.758602000  0.000000000  0.504284000
H -0.758602000  0.000000000  0.504284000
""",
        encoding="utf-8",
    )

    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections

    source = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, source)
    write_validation_section(source)
    write_gicforge_build_sections(source, symmetrize=False, symmetry_group="C1")

    model = coordinate_model_from_xyzin(
        source,
        kind="sonic",
        task_regime="MINIMUM",
        matrix_free=True,
    )
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.758602, 0.0, 0.504284),
            (-0.758602, 0.0, 0.504284),
        ),
        dtype=float,
    )
    service = GeometryEvaluationService(
        xyzin_path=source,
        run_dir=tmp_path / "run",
        coordinate_model=model,
        engine_command="unused",
        settings=OptimizerSettings(step_model="lbfgs"),
    )

    assert model.directions_angstrom.shape == (len(model.labels), 0)
    assert service._matrix_free_sonic is True
    with np.testing.assert_raises_regex(RuntimeError, "no materialized Cartesian"):
        service.coordinate_directions(coordinates)


def test_small_qualified_sonic_chart_keeps_exact_local_route(tmp_path: Path) -> None:
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        """3
water
O  0.000000000  0.000000000  0.000000000
H  0.758602000  0.000000000  0.504284000
H -0.758602000  0.000000000  0.504284000
""",
        encoding="utf-8",
    )
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections

    source = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, source)
    write_validation_section(source)
    write_gicforge_build_sections(source, symmetrize=False, symmetry_group="C1")
    model = coordinate_model_from_xyzin(
        source,
        kind="sonic",
        task_regime="MINIMUM",
        matrix_free=True,
        pair_error_tolerance=1.0e-4,
    )
    service = GeometryEvaluationService(
        xyzin_path=source,
        run_dir=tmp_path / "run-local",
        coordinate_model=model,
        engine_command="unused",
        settings=OptimizerSettings(step_model="lbfgs"),
    )

    assert model.directions_angstrom.shape[1] == 9
    assert service._matrix_free_sonic is False
    assert service.settings.smith_refresh_interval == 0
