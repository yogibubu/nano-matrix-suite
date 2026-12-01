from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_gui import (
    KEYMAKER_EXPLOITATION_PATHS,
    KEYMAKER_SCIENTIFIC_PATHS,
    keymaker_scientific_path_route,
    normalize_keymaker_stationary_point,
)
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline
from matrix_link import validate_link_onic_contract
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith import sonic_definition_identity_sha256
from matrix_smith import write_gicforge_build_sections


def test_keymaker_has_four_explicit_scientific_paths() -> None:
    assert KEYMAKER_SCIENTIFIC_PATHS == (
        "exploration",
        "transition_state_search",
        "minimum",
        "transition_state",
    )
    assert KEYMAKER_EXPLOITATION_PATHS == ("minimum", "transition_state")
    assert keymaker_scientific_path_route("exploration").orientation == "CONIC"
    ts_search = keymaker_scientific_path_route("transition-state-search")
    assert ts_search.menu == "exploration"
    assert ts_search.orientation == "SONIC"
    assert ts_search.artifact_role == "temporary_ts_seed_search_chart"
    assert ts_search.purpose == "initial_transition_state_seed_search"
    assert keymaker_scientific_path_route("minimum").purpose == "minimum_exploitation"
    assert keymaker_scientific_path_route("transition-state").purpose == (
        "transition_state_exploitation"
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    (("minimum", "minimum"), ("transition-state", "transition_state")),
)
def test_keymaker_normalizes_only_supported_exploitation_paths(value: str, expected: str) -> None:
    assert normalize_keymaker_stationary_point(value) == expected


def test_keymaker_rejects_an_unknown_exploitation_stationary_point() -> None:
    with pytest.raises(ValueError, match="must be minimum or transition_state"):
        normalize_keymaker_stationary_point("saddle")


@pytest.mark.parametrize(
    ("stationary_point", "purpose", "protocol"),
    (
        ("minimum", "minimum_exploitation", "optimization.minimum.v1"),
        (
            "transition-state",
            "transition_state_exploitation",
            "optimization.transition_state.v1",
        ),
    ),
)
def test_keymaker_exploitation_freezes_distinct_minimum_and_ts_contracts(
    tmp_path: Path,
    stationary_point: str,
    purpose: str,
    protocol: str,
) -> None:
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.758602 0.000000 0.504284\n"
        "H -0.758602 0.000000 0.504284\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)

    pipeline = KeymakerPipeline(tmp_path / "project")
    pipeline.register_existing_input("exploitation", role="system_geometry", path=xyzin)
    state = pipeline.prepare_menu_request(
        "exploitation",
        options={
            "stationary_point": stationary_point,
            "qm_program": "pyscf",
            "optimizer": "link",
            "cpu_cores": 1,
            "memory_gb": 1,
        },
    )
    pipeline.dry_run_menu("exploitation")

    request_path = Path(state["menus"]["exploitation"]["request_path"])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    launch_spec = json.loads(
        (request_path.parent / "qm-input" / "launch-spec.json").read_text(encoding="utf-8")
    )
    normalized = stationary_point.replace("-", "_")
    assert request["scientific_path"] == normalized
    assert request["options"]["stationary_point"] == normalized
    assert request["options"]["onic_purpose"] == purpose
    assert request["dag"]["calculation_protocol"] == protocol
    assert launch_spec["scientific_path"] == normalized
    assert launch_spec["stationary_point"] == normalized
    assert launch_spec["calculation_protocol"] == protocol
    assert launch_spec["chart_lifecycle"] is True


def test_keymaker_ts_exploitation_invokes_link_with_chart_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from matrix_gui import keymaker_exploitation

    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.758602 0.000000 0.504284\n"
        "H -0.758602 0.000000 0.504284\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)

    pipeline = KeymakerPipeline(tmp_path / "project")
    pipeline.register_existing_input("exploitation", role="system_geometry", path=xyzin)
    state = pipeline.prepare_menu_request(
        "exploitation",
        options={
            "stationary_point": "transition_state",
            "qm_program": "pyscf",
            "optimizer": "link",
            "cpu_cores": 1,
            "memory_gb": 1,
        },
    )
    pipeline.dry_run_menu("exploitation")
    request_path = Path(state["menus"]["exploitation"]["request_path"])
    captured: list[tuple[str, ...]] = []

    def fake_run(command, *, cwd, check):
        del cwd, check
        arguments = tuple(str(item) for item in command)
        captured.append(arguments)
        optimized = Path(arguments[arguments.index("--optimized-xyzin") + 1])
        run_dir = Path(arguments[arguments.index("--run-dir") + 1])
        optimized.write_text(xyzin.read_text(encoding="utf-8"), encoding="utf-8")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "optimizer_summary.json").write_text(
            json.dumps({"optimization_steps": 7}), encoding="utf-8"
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(keymaker_exploitation.subprocess, "run", fake_run)
    assert keymaker_exploitation.run_exploitation(request_path) == 0
    assert len(captured) == 1
    arguments = captured[0]
    assert "--chart-lifecycle" in arguments
    assert "--compute-final-hessian" in arguments
    assert "--coordinate" not in arguments
    position = arguments.index("--stationary-point")
    assert arguments[position + 1] == "transition-state"
    result = json.loads(
        Path(json.loads(request_path.read_text(encoding="utf-8"))["expected_result"]).read_text(
            encoding="utf-8"
        )
    )
    assert result["scientific_path"] == "transition_state"
    assert result["stationary_point"] == "transition_state"


def test_keymaker_web_exploitation_exposes_the_minimum_ts_choice() -> None:
    root = Path(__file__).parents[1] / "packages/matrix-gui/src/matrix_gui/web"
    html = (root / "index.html").read_text(encoding="utf-8")
    javascript = (root / "app.js").read_text(encoding="utf-8")

    assert 'id="qm-stationary-point"' in html
    assert 'value="minimum"' in html
    assert 'value="transition_state"' in html
    assert "stationary_point: $('#qm-stationary-point').value" in javascript
    assert "$('#qm-coordinate-scope').value = 'full'" in javascript
    assert "$('#qm-hessian').checked = true" in javascript


def test_keymaker_native_gdv_ts_uses_readallgic_ts_route(tmp_path: Path) -> None:
    from matrix_gui.keymaker_exploitation import _write_gaussian_exploitation_input

    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.758602 0.000000 0.504284\n"
        "H -0.758602 0.000000 0.504284\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)
    target = tmp_path / "ts.gjf"

    _write_gaussian_exploitation_input(
        source=xyzin,
        target=target,
        atoms=("O", "H", "H"),
        coordinates=((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284), (-0.758602, 0.0, 0.504284)),
        options={"gdv_coordinates": "sonic"},
        optimizer="native",
        stationary_point="transition_state",
        charge=0,
        multiplicity=1,
    )

    route = target.read_text(encoding="utf-8").casefold()
    assert "opt=(ts,calchffc,noeigentest,readallgic)" in route


@pytest.mark.parametrize(
    ("menu", "orientation", "role"),
    (
        ("exploration", "CONIC", "definitive_geometry"),
        ("exploitation", "SONIC", "seed_geometry"),
    ),
)
def test_keymaker_materializes_the_mandatory_branch_chart_from_oracle_contract(
    tmp_path: Path,
    menu: str,
    orientation: str,
    role: str,
) -> None:
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.758602 0.000000 0.504284\n"
        "H -0.758602 0.000000 0.504284\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)

    pipeline = KeymakerPipeline(tmp_path / menu)
    pipeline.register_existing_input(menu, role="system_geometry", path=xyzin)
    state = pipeline.prepare_menu_request(
        menu,
        options=(
            {
                "qm_program": "pyscf",
                "optimizer": "link",
                "cpu_cores": 1,
                "memory_gb": 1,
            }
            if menu == "exploitation"
            else None
        ),
    )
    pipeline.dry_run_menu(menu)

    request_path = Path(state["menus"][menu]["request_path"])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    record = next(
        item
        for item in request["inputs"]
        if item.get("role") == role and item.get("onic_orientation") == orientation
    )
    definition = read_gic_definition_from_xyzin(Path(record["path"]))
    gate = validate_link_onic_contract(
        Path(record["path"]),
        definition=definition,
        orientation=orientation,
    )

    assert request["options"]["onic_orientation"] == orientation
    assert request["options"]["onic_core"] == "ONIC"
    assert "ONIC_CORE COMMON_TYPED_NONREDUNDANT_ALGEBRA" in definition.semantic_diagnostics
    assert f"CHART_ORIENTATION {orientation}" in definition.semantic_diagnostics
    assert gate.status == "PASS"
    assert gate.orientation == orientation
    assert request["onic_handoff"] == {
        "schema": "matrix.keymaker.onic_handoff.v1",
        "core": "ONIC",
        "taxonomy": ["TONIC", "CONIC", "SONIC"],
        "menu": menu,
        "orientation": orientation,
        "purpose": (
            "continuous_exploration" if menu == "exploration" else "symmetry_oriented_exploitation"
        ),
        "artifact_role": role,
        "owner": "SMITH",
        "consumer": "LINK",
        "source_path": str(Path(record["path"]).resolve()),
        "contract_kind": "FROZEN_GIC_CHART",
        "contract_schema": definition.contract_schema_version,
        "contract_identity_sha256": sonic_definition_identity_sha256(definition),
        "target_rank": definition.target_rank,
        "block_identifiers": [],
        "validation": "PASS",
        "direct_launch_ready": True,
        "immutable": True,
        "keymaker_coordinate_interpretation": "FORBIDDEN",
        "route": {
            "menu": menu,
            "orientation": orientation,
            "artifact_role": role,
            "purpose": (
                "continuous_exploration"
                if menu == "exploration"
                else "symmetry_oriented_exploitation"
            ),
            "core": "ONIC",
        },
    }
    if menu == "exploitation":
        from matrix_gui.keymaker_exploitation import (
            _validated_onic_handoff,
            prepare_exploitation_input,
        )

        launch_spec = json.loads(
            (request_path.parent / "qm-input" / "launch-spec.json").read_text(encoding="utf-8")
        )
        assert launch_spec["onic_handoff"] == request["onic_handoff"]
        tampered = json.loads(json.dumps(request))
        tampered["onic_handoff"]["contract_identity_sha256"] = "0" * 64
        tampered_path = request_path.with_name("tampered-request.json")
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match="no longer matches the frozen SMITH artifact"):
            prepare_exploitation_input(tampered_path)

        linked = tmp_path / "remote-release-link.xyzin"
        linked.symlink_to(Path(record["path"]))
        relocated = json.loads(json.dumps(request))
        relocated["onic_handoff"]["source_path"] = str(linked)
        verified = _validated_onic_handoff(relocated)
        assert verified is not None
        assert verified["source_path"] == str(Path(record["path"]).resolve())


def test_keymaker_refuses_an_orientation_override(tmp_path: Path) -> None:
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path / "project")
    pipeline.register_existing_input(
        "exploitation",
        role="system_geometry",
        path=source,
    )

    with pytest.raises(ValueError, match="requires the frozen SONIC orientation"):
        pipeline.prepare_menu_request(
            "exploitation",
            options={"onic_orientation": "CONIC"},
        )


def test_keymaker_refuses_to_launch_a_branch_without_oracle_contract(tmp_path: Path) -> None:
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path / "project")
    pipeline.register_existing_input("exploration", role="system_geometry", path=source)
    pipeline.prepare_menu_request("exploration")

    with pytest.raises(ValueError, match="ORACLE_SONIC_CONTRACT"):
        pipeline.dry_run_menu("exploration")
