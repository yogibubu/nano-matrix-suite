from __future__ import annotations

from pathlib import Path
import shutil

import pytest


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "benchmarks/smith/baker_ts/gdv_sonic_reference/manifest.tsv"


def test_baker_reference_corpus_has_25_immutable_entries() -> None:
    from matrix_link import load_frozen_chart_reference

    references = [load_frozen_chart_reference(CORPUS, case) for case in range(1, 26)]

    assert [item.case_id for item in references] == list(range(1, 26))
    assert len({item.xyzin_sha256 for item in references}) == 25
    assert all(item.xyzin_path.is_file() for item in references)
    assert all(item.current_runtime_compatible for item in references)


def test_all_runtime_compatible_baker_references_certify() -> None:
    from matrix_link import load_frozen_chart_reference

    certified = []
    for case in range(1, 26):
        reference = load_frozen_chart_reference(CORPUS, case)
        audit = reference.validate(reference.xyzin_path)
        assert audit.case_id == case
        assert audit.target_rank == reference.target_rank
        certified.append(case)

    assert certified == list(range(1, 26))


@pytest.mark.parametrize("case", [1, 2, 3, 15])
def test_pilot_reference_certifies_exact_historical_chart(case: int) -> None:
    from matrix_link import load_frozen_chart_reference

    reference = load_frozen_chart_reference(CORPUS, case)
    audit = reference.validate(reference.xyzin_path)

    assert audit.case_id == case
    assert audit.lifecycle_policy == "DISABLED_IMMUTABLE_REPLAY"
    assert audit.xyzin_sha256 == reference.xyzin_sha256
    assert audit.sonic_definition_sha256 == reference.sonic_definition_sha256
    assert audit.geometry_sha256 == reference.geometry_sha256
    assert audit.target_rank == reference.target_rank


def test_replay_rejects_even_a_byte_only_input_change(tmp_path: Path) -> None:
    from matrix_link import FrozenChartReplayError, load_frozen_chart_reference

    reference = load_frozen_chart_reference(CORPUS, 2)
    changed = tmp_path / reference.xyzin_path.name
    shutil.copyfile(reference.xyzin_path, changed)
    changed.write_bytes(changed.read_bytes() + b"\n")

    with pytest.raises(FrozenChartReplayError, match="input bytes differ"):
        reference.validate(changed)


def test_ts20_current_chart_excludes_the_reactive_linear_bend_pair() -> None:
    from matrix_core import read_basic_section
    from matrix_link import load_frozen_chart_reference
    from matrix_smith import read_gic_definition_from_xyzin

    reference = load_frozen_chart_reference(CORPUS, 20)
    definition = read_gic_definition_from_xyzin(
        reference.xyzin_path, allow_legacy_out_of_plane=True
    )

    assert reference.current_runtime_compatible is True
    assert reference.gdv_iterations == 9
    assert read_basic_section(reference.xyzin_path).charge == 1
    assert all(primitive.family != "LINEAR_BEND" for primitive in definition.primitives)
    reference.validate(reference.xyzin_path)


def test_transition_state_runtime_uses_complete_frozen_coordinate_order() -> None:
    from matrix_link import coordinate_model_from_xyzin, load_frozen_chart_reference
    from matrix_smith import read_gic_definition_from_xyzin

    reference = load_frozen_chart_reference(CORPUS, 2)
    definition = read_gic_definition_from_xyzin(reference.xyzin_path)
    model = coordinate_model_from_xyzin(
        reference.xyzin_path,
        kind="sonic",
        task_regime="TRANSITION_STATE",
    )

    assert model.labels == tuple(gic.name or gic.identifier for gic in definition.gics)
    assert len(model.labels) == reference.target_rank == 6
    assert "AppTors001" in model.labels


def test_immutable_replay_rejects_a_symmetry_reduced_ts_runtime(tmp_path: Path) -> None:
    from matrix_link import (
        OptimizerSettings,
        coordinate_model_from_xyzin,
        load_frozen_chart_reference,
        optimize_geometry,
    )

    reference = load_frozen_chart_reference(CORPUS, 2)
    reduced = coordinate_model_from_xyzin(reference.xyzin_path, kind="sonic")

    assert len(reduced.labels) == 5
    with pytest.raises(ValueError, match="complete frozen SMITH coordinate order"):
        optimize_geometry(
            reference.xyzin_path,
            run_dir=tmp_path / "optimization",
            coordinate_model=reduced,
            settings=OptimizerSettings(stationary_point="transition-state"),
            frozen_chart_reference=reference,
        )


def test_link_rejects_a_symmetry_reduced_ts_runtime_without_replay(tmp_path: Path) -> None:
    from matrix_link import (
        OptimizerSettings,
        coordinate_model_from_xyzin,
        load_frozen_chart_reference,
        optimize_geometry,
    )

    reference = load_frozen_chart_reference(CORPUS, 2)
    reduced = coordinate_model_from_xyzin(reference.xyzin_path, kind="sonic")

    with pytest.raises(ValueError, match="complete frozen SMITH coordinate order"):
        optimize_geometry(
            reference.xyzin_path,
            run_dir=tmp_path / "optimization",
            coordinate_model=reduced,
            settings=OptimizerSettings(stationary_point="transition-state"),
        )


def test_immutable_replay_rejects_dynamic_chart_lifecycle(tmp_path: Path) -> None:
    from matrix_link import (
        OptimizerSettings,
        chart_lifecycle_controller_from_xyzin,
        coordinate_model_from_xyzin,
        load_frozen_chart_reference,
        optimize_geometry,
    )

    reference = load_frozen_chart_reference(CORPUS, 1)
    model = coordinate_model_from_xyzin(reference.xyzin_path, kind="sonic")
    controller = chart_lifecycle_controller_from_xyzin(
        reference.xyzin_path,
        run_dir=tmp_path / "lifecycle",
        coordinate_model=model,
        stationary_point="transition-state",
    )

    with pytest.raises(ValueError, match="forbids dynamic chart lifecycle"):
        optimize_geometry(
            reference.xyzin_path,
            run_dir=tmp_path / "optimization",
            coordinate_model=model,
            settings=OptimizerSettings(stationary_point="transition-state"),
            chart_lifecycle_controller=controller,
            frozen_chart_reference=reference,
        )


def test_cli_exposes_explicit_manifest_and_case_pair() -> None:
    from matrix_cli.parser import build_parser

    args = build_parser(repo_root=ROOT).parse_args(
        [
            "link",
            "optimize",
            "case.xyzin",
            "--run-dir",
            "run",
            "--backend",
            "gdv",
            "--frozen-chart-manifest",
            str(CORPUS),
            "--frozen-chart-case",
            "02_hcch",
        ]
    )

    assert args.frozen_chart_manifest == CORPUS
    assert args.frozen_chart_case == "02_hcch"
