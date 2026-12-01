from __future__ import annotations

import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from matrix_gui.web_app import create_server


def _post(root: str, token: str, payload: dict[str, object]) -> dict[str, object]:
    request = Request(
        f"{root}/api/pipeline",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Matrix-Session": token,
        },
        method="POST",
    )
    with urlopen(request) as response:
        return json.load(response)


def test_keymaker_operational_center_end_to_end(tmp_path):
    session_root = tmp_path / "session"
    fork_root = tmp_path / "variant"
    server = create_server(session_root, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    root = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{root}/") as response:
            html = response.read().decode()
        assert 'id="problem-screen"' in html
        assert 'data-problem="molecule"' in html
        assert 'data-problem="fragments"' in html
        assert 'data-stage-panel="exploitation"' in html
        assert 'data-stage-panel="prediction_assignment"' in html
        assert 'data-stage-panel="properties"' not in html
        assert 'data-stage-panel="refinement"' not in html

        with urlopen(f"{root}/api/bootstrap") as response:
            bootstrap = json.load(response)
        token = bootstrap["session_token"]
        operations = bootstrap["pipeline"]["operations"]
        assert operations["properties_batches"]["schema"].endswith(".v1")
        assert operations["migration"]["required"] is False
        assert operations["unified_viewer"]["schema"].endswith(".v1")
        assert operations["session_archive"]["sessions"]
        assert operations["global_preflight"]["status"] == "not_run"
        assert operations["automatic_recovery"]["schema"].endswith(".v1")
        assert operations["remote_transfers"]["transfers"] == []

        denied = Request(
            f"{root}/api/pipeline",
            data=json.dumps({"action": "inspect_storage"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as denied_error:
            urlopen(denied)
        assert denied_error.value.code == 403

        inspected = _post(
            root,
            token,
            {"action": "inspect_storage", "quota_gb": 0.25},
        )
        storage = inspected["pipeline"]["operations"]["storage"]
        assert storage["quota_gb"] == 0.25
        assert 0 <= storage["usage_fraction"] < 1
        assert storage["confirmation_token"]

        preflight = _post(
            root,
            token,
            {"action": "global_preflight", "quota_gb": 0.25},
        )
        assert preflight["pipeline"]["operations"]["global_preflight"]["ready"] is True

        recovered = _post(
            root,
            token,
            {"action": "automatic_recovery", "reconcile": True},
        )
        assert recovered["pipeline"]["operations"]["automatic_recovery"]["jobs"] == []

        runtime = _post(
            root,
            token,
            {
                "action": "adaptive_runtime",
                "tool_action": "link.optimize",
                "system_size": 4,
            },
        )
        assert (
            runtime["pipeline"]["presentation"]["adaptive_runtime_estimate"][
                "confidence"
            ]
            == "provisional"
        )

        forked = _post(
            root,
            token,
            {
                "action": "fork_session",
                "destination": str(fork_root),
                "label": "E2E variant",
            },
        )
        assert fork_root.is_dir()
        assert (
            forked["pipeline"]["presentation"]["last_session_fork"][
                "destination_root"
            ]
            == str(fork_root.resolve())
        )

        compared = _post(
            root,
            token,
            {"action": "compare_variants", "other_root": str(fork_root)},
        )
        assert (
            compared["pipeline"]["presentation"]["variant_comparison"][
                "right_root"
            ]
            == str(fork_root.resolve())
        )

        units = _post(root, token, {"action": "validate_units"})
        assert units["pipeline"]["presentation"]["unit_coherence"]["valid"] is True

        credentials = _post(root, token, {"action": "inspect_credentials"})
        assert (
            credentials["pipeline"]["presentation"]["credential_diagnostics"][
                "secrets_persisted"
            ]
            is False
        )

        notifications = _post(
            root,
            token,
            {
                "action": "configure_notifications",
                "enabled": True,
                "minimum_severity": "warning",
                "kinds": {"session_complete": True},
            },
        )
        assert (
            notifications["pipeline"]["operations"]["notifications"][
                "preferences"
            ]["minimum_severity"]
            == "warning"
        )

        package_path = tmp_path / "reproducibility.zip"
        packaged = _post(
            root,
            token,
            {
                "action": "reproducibility_package",
                "target": str(package_path),
            },
        )
        assert package_path.is_file()
        assert (
            packaged["pipeline"]["presentation"]["reproducibility_package"]["path"]
            == str(package_path.resolve())
        )

        baseline = tmp_path / "baseline.json"
        candidate = tmp_path / "candidate.json"
        baseline.write_text('{"energy":-1.0}\n', encoding="utf-8")
        candidate.write_text('{"energy":-1.1}\n', encoding="utf-8")
        differential = _post(
            root,
            token,
            {
                "action": "differential_validation",
                "baseline": str(baseline),
                "candidate": str(candidate),
            },
        )
        assert (
            differential["pipeline"]["presentation"]["differential_validation"][
                "valid"
            ]
            is False
        )

        expert = _post(
            root,
            token,
            {"action": "experience_mode", "mode": "expert"},
        )
        assert expert["pipeline"]["presentation"]["experience_mode"] == "expert"

        searched = _post(
            root,
            token,
            {"action": "archive_search", "query": "E2E variant"},
        )
        results = searched["pipeline"]["presentation"]["archive_search"]["results"]
        assert [item["label"] for item in results] == ["E2E variant"]

        locale_request = Request(
            f"{root}/api/locale",
            data=json.dumps({"locale": "en"}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Matrix-Session": token,
            },
            method="POST",
        )
        with urlopen(locale_request) as response:
            english = json.load(response)
        assert english["locale"] == "en"
        assert english["pipeline"]["operations"]["unified_viewer"]["views"] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
