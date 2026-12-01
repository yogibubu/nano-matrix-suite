from __future__ import annotations

import json

import pytest

from matrix_cli.parser import build_parser
from matrix_gui.actions import link_optimize_action
from matrix_gui.project import open_matrix_project
from matrix_qm import (
    CanonicalQMRequest,
    canonical_qm_request_from_dict,
    resolve_canonical_qm_run,
)


def _request(**updates: object) -> CanonicalQMRequest:
    values: dict[str, object] = {
        "level_or_profile": "PRE0",
        "backend": "xtb",
        "electronic_state": "ground",
        "spin": "closed_shell",
        "state_root": None,
        "target_state_spin": None,
        "charge": 0,
        "multiplicity": 1,
        "atomic_numbers": (1, 1),
        "ecp_mask": (False, False),
        "derivative": "gradient",
        "derivative_mode": "analytic",
        "accelerator": "none",
        "platform": "macos-arm64",
        "application_domain": "ordinary_neutral",
        "single_reference_confirmed": True,
        "basis_available": None,
        "basis_source": None,
        "validation_mode": True,
    }
    values.update(updates)
    return CanonicalQMRequest(**values)  # type: ignore[arg-type]


def test_keymaker_and_cli_share_request_resolver_entrypoint_and_hash(tmp_path) -> None:
    xyzin = tmp_path / "hydrogen.xyzin"
    xyzin.write_text(
        "2\nhydrogen\nH 0 0 0\nH 0 0 0.75\n#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    request_path = tmp_path / "canonical-request.json"
    request_path.write_text(
        json.dumps(_request().to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    expected = resolve_canonical_qm_run(_request())
    run_dir = tmp_path / "run"
    action = link_optimize_action(
        open_matrix_project(xyzin, workdir=tmp_path / "workspace"),
        backend="auto",
        run_dir=run_dir,
        optimized_xyzin=tmp_path / "optimized.xyzin",
        canonical_qm_request=request_path,
        canonical_qm_run_sha256=expected.manifest_sha256,
    )

    command = action.request.command
    matrix_index = command.index("link")
    parsed = build_parser().parse_args(command[matrix_index:])
    copied_request = json.loads(parsed.canonical_qm_request.read_text(encoding="utf-8"))
    cli_resolved = resolve_canonical_qm_run(canonical_qm_request_from_dict(copied_request))
    keymaker_run = json.loads((run_dir / "canonical_qm_run.json").read_text())

    assert parsed.link_command == "optimize"
    assert parsed.canonical_qm_run_sha256 == expected.manifest_sha256
    assert cli_resolved.manifest_sha256 == expected.manifest_sha256
    assert keymaker_run["manifest_sha256"] == expected.manifest_sha256
    assert "--backend" not in command
    assert "--method" not in command
    assert "--basis" not in command
    assert "initialization-run" not in command


def test_keymaker_rejects_canonical_hash_or_scientific_override_drift(tmp_path) -> None:
    xyzin = tmp_path / "hydrogen.xyzin"
    xyzin.write_text(
        "2\nhydrogen\nH 0 0 0\nH 0 0 0.75\n#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    request_path = tmp_path / "canonical-request.json"
    request_path.write_text(json.dumps(_request().to_dict()), encoding="utf-8")
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")

    with pytest.raises(RuntimeError, match="preflight hash"):
        link_optimize_action(
            project,
            backend="auto",
            run_dir=tmp_path / "hash-run",
            optimized_xyzin=tmp_path / "optimized.xyzin",
            canonical_qm_request=request_path,
            canonical_qm_run_sha256="0" * 64,
        )
    with pytest.raises(ValueError, match="reject route"):
        link_optimize_action(
            project,
            backend="auto",
            run_dir=tmp_path / "override-run",
            optimized_xyzin=tmp_path / "optimized.xyzin",
            canonical_qm_request=request_path,
            route="water-only-patch",
        )


@pytest.mark.parametrize(
    ("qm_request", "capability_id"),
    (
        (_request(), "xtb.gfn2.ground.any.v1"),
        (
            _request(
                level_or_profile="L1",
                backend="pyscf",
                derivative_mode="composed_analytic",
                accelerator="density_fitting",
                basis_available=True,
                basis_source="pyscf_builtin:def2-SVP",
            ),
            "pyscf.pbe0d3bj.def2svp.rks.v1",
        ),
        (
            _request(
                level_or_profile="L2",
                backend="orca",
                derivative_mode="link_numerical_energy",
                accelerator="rijcosx",
                basis_available=True,
                basis_source="orca_builtin:def2-TZVP",
            ),
            "orca.rimp2.def2tzvp.rhf.fc.energy-only.v1",
        ),
    ),
)
def test_keymaker_uses_the_same_exact_manifest_path_for_every_primary_backend(
    tmp_path, qm_request: CanonicalQMRequest, capability_id: str
) -> None:
    xyzin = tmp_path / "hydrogen.xyzin"
    xyzin.write_text(
        "2\nhydrogen\nH 0 0 0\nH 0 0 0.75\n#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    request_path = tmp_path / "canonical-request.json"
    request_path.write_text(
        json.dumps(qm_request.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    resolved = resolve_canonical_qm_run(qm_request)
    run_dir = tmp_path / "run"

    action = link_optimize_action(
        open_matrix_project(xyzin, workdir=tmp_path / "workspace"),
        backend="auto",
        run_dir=run_dir,
        optimized_xyzin=tmp_path / "optimized.xyzin",
        canonical_qm_request=request_path,
        canonical_qm_run_sha256=resolved.manifest_sha256,
    )

    command = action.request.command
    recorded = json.loads((run_dir / "canonical_qm_run.json").read_text(encoding="utf-8"))
    assert recorded["capability"]["record"]["id"] == capability_id
    assert recorded["manifest_sha256"] == resolved.manifest_sha256
    for forbidden in (
        "--backend",
        "--method",
        "--basis",
        "--route",
        "--gradient-mode",
        "--numerical-gradient-stencil",
    ):
        assert forbidden not in command
