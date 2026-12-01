#!/usr/bin/env python3
"""Run the consolidated MATRIX release gate and emit one evidence report."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Sequence


RELEASE_GATE_SCHEMA = "matrix.keymaker.release_gate.v1"
RELEASE_GATE_CHECKPOINT_SCHEMA = "matrix.keymaker.release_gate_checkpoint.v1"


@dataclass(frozen=True)
class GateStage:
    name: str
    command: tuple[str, ...]
    artifacts: tuple[str, ...] = ()


def build_release_gate_plan(
    root: Path,
    output: Path,
    *,
    tag: str,
    environment: Path,
    revision: str,
    skip_tests: bool = False,
) -> tuple[GateStage, ...]:
    """Return the deterministic commands owned by the Keymaker release gate."""

    python = sys.executable
    stages: list[GateStage] = [
        GateStage(
            "remote_connectivity_preflight",
            (
                python,
                "tools/release/check_remote_connectivity.py",
                "--environment",
                str(environment),
                "--output",
                str(output / "remote-connectivity-preflight.json"),
            ),
            (str(output / "remote-connectivity-preflight.json"),),
        ),
        GateStage(
            "local_wheelhouse",
            (
                python,
                "tools/build/build_matrix_wheelhouse.py",
                str(output / "local" / "wheelhouse"),
            ),
            (str(output / "local" / "wheelhouse" / "matrix-wheelhouse-manifest.json"),),
        )
    ]
    if not skip_tests:
        stages.extend(
            (
                GateStage(
                    "materialize_local_test_extensions",
                    (
                        python,
                        "tools/release/materialize_test_native_extensions.py",
                        str(output / "local" / "wheelhouse"),
                    ),
                    (),
                ),
                GateStage("full_test_suite", (python, "-m", "pytest", "-q")),
            )
        )
    stages.extend(
        (
            GateStage(
                "local_runtime_manifest",
                (
                    python,
                    "-m",
                    "matrix_core.runtime_manifest",
                    "--output",
                    str(output / "local" / "runtime-manifest.json"),
                ),
                (str(output / "local" / "runtime-manifest.json"),),
            ),
            GateStage(
                "local_clean_install",
                (
                    python,
                    "tools/release/validate_wheelhouse_install.py",
                    str(output / "local" / "wheelhouse"),
                    str(output / "local" / "clean-install"),
                ),
                (str(output / "local" / "clean-install" / "qualification.json"),),
            ),
            GateStage(
                "remote_native_wheelhouses_and_clean_installs",
                (
                    python,
                    "tools/release/qualify_remote_wheelhouses.py",
                    "--environment",
                    str(environment),
                    "--tag",
                    tag,
                    "--revision",
                    revision,
                    "--output",
                    str(output / "remote-wheelhouse-qualification.json"),
                ),
                (str(output / "remote-wheelhouse-qualification.json"),),
            ),
            GateStage(
                "scientific_artifact_parity",
                (
                    python,
                    "tools/audit/check_cross_architecture_parity.py",
                    "--environment",
                    str(environment),
                    "--local-root",
                    str(root),
                    "--output",
                    str(output / "artifact-parity.json"),
                ),
                (str(output / "artifact-parity.json"),),
            ),
            GateStage(
                "native_numerical_parity",
                (
                    str(output / "local" / "clean-install" / "venv" / "bin" / "python"),
                    "tools/audit/check_native_numerical_parity.py",
                    "--environment",
                    str(environment),
                    "--qualification",
                    str(output / "remote-wheelhouse-qualification.json"),
                    "--output",
                    str(output / "native-numerical-parity.json"),
                ),
                (str(output / "native-numerical-parity.json"),),
            ),
            GateStage(
                "multihost_scientific_smoke",
                (
                    python,
                    "tools/release/run_multihost_scientific_smoke.py",
                    "--environment",
                    str(environment),
                    "--qualification",
                    str(output / "remote-wheelhouse-qualification.json"),
                    "--local-python",
                    str(output / "local" / "clean-install" / "venv" / "bin" / "python"),
                    "--local-output",
                    str(output / "local" / "scientific-smoke"),
                    "--tag",
                    tag,
                    "--revision",
                    revision,
                    "--output",
                    str(output / "multihost-scientific-smoke.json"),
                ),
                (str(output / "multihost-scientific-smoke.json"),),
            ),
            GateStage(
                "compact_local_clean_install_evidence",
                (
                    python,
                    "tools/release/compact_clean_install_evidence.py",
                    str(output / "local" / "clean-install"),
                ),
                (str(output / "local" / "clean-install" / "qualification.json"),),
            ),
            GateStage(
                "host_dependency_locks",
                (
                    python,
                    "tools/release/generate_host_constraints.py",
                    "--environment",
                    str(environment),
                    "--output",
                    str(output / "host-locks"),
                    "--source-tag",
                    tag,
                ),
                (str(output / "host-locks" / "host-lock-manifest.json"),),
            ),
            GateStage(
                "rollback_drill",
                (
                    python,
                    "tools/release/verify_cutover_rollback.py",
                    "--environment",
                    str(environment),
                    "--output",
                    str(output / "rollback-drill.json"),
                ),
                (str(output / "rollback-drill.json"),),
            ),
        )
    )
    return tuple(stages)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *arguments: str) -> str:
    return subprocess.check_output(("git", *arguments), cwd=root, text=True).strip()


def _assert_clean_checkout(root: Path) -> None:
    dirty = _git(root, "status", "--porcelain")
    if dirty:
        raise RuntimeError("the Keymaker release gate requires a clean checkout")


def _write_checkpoint(path: Path, payload: dict[str, object]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _artifact_hashes(stage: GateStage) -> dict[str, str]:
    hashes = {}
    for value in stage.artifacts:
        path = Path(value)
        if not path.is_file():
            raise RuntimeError(f"release-gate stage did not produce {path}: {stage.name}")
        hashes[str(path)] = _sha256(path)
    return hashes


def _checkpoint_stage_valid(stage: GateStage, record: object) -> bool:
    if not isinstance(record, dict):
        return False
    if record.get("status") != "PASS" or record.get("command") != list(stage.command):
        return False
    artifacts = record.get("artifacts")
    if not isinstance(artifacts, dict):
        return False
    return all(
        Path(path).is_file() and _sha256(Path(path)) == digest
        for path, digest in artifacts.items()
    ) and set(artifacts) == set(stage.artifacts)


def _source_environment(root: Path) -> dict[str, str]:
    """Pin subprocess imports to the checkout being qualified."""

    environment = os.environ.copy()
    source_roots = sorted(root.glob("packages/*/src"))
    environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in source_roots)
    return environment


def _verify_tag(root: Path, tag: str, allowed_signers: Path | None) -> dict[str, str]:
    tag_object = _git(root, "rev-parse", tag)
    commit = _git(root, "rev-parse", f"{tag}^{{}}")
    body = _git(root, "cat-file", "-p", tag)
    if "-----BEGIN SSH SIGNATURE-----" not in body and "-----BEGIN PGP SIGNATURE-----" not in body:
        raise RuntimeError(f"release tag is not signed: {tag}")
    verification = "SIGNED_TAG_PRESENT"
    if allowed_signers is not None:
        subprocess.run(
            (
                "git",
                "-c",
                f"gpg.ssh.allowedSignersFile={allowed_signers.expanduser().resolve()}",
                "verify-tag",
                tag,
            ),
            cwd=root,
            check=True,
        )
        verification = "CRYPTOGRAPHICALLY_VERIFIED"
    return {
        "tag": tag,
        "tag_object": tag_object,
        "commit": commit,
        "verification": verification,
    }


def _spdx_from_wheelhouse(output: Path, tag: str) -> Path:
    manifest_path = output / "local" / "wheelhouse" / "matrix-wheelhouse-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    packages = []
    for index, wheel in enumerate(manifest["wheels"], 1):
        distribution = wheel["filename"].split(f"-{manifest['matrix_version']}", 1)[0]
        name = distribution.replace("_", "-")
        packages.append(
            {
                "SPDXID": f"SPDXRef-Package-{index}",
                "name": name,
                "versionInfo": manifest["component_versions"][name],
                "downloadLocation": "NOASSERTION",
                "filesAnalyzed": False,
                "licenseConcluded": "NOASSERTION",
                "licenseDeclared": "NOASSERTION",
                "copyrightText": "NOASSERTION",
                "checksums": [{"algorithm": "SHA256", "checksumValue": wheel["sha256"]}],
            }
        )
    payload = {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": tag,
        "documentNamespace": (f"https://nano-matrix.local/spdx/{manifest['matrix_revision']}"),
        "creationInfo": {
            "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "creators": ["Tool: matrix-keymaker-release-gate"],
        },
        "packages": packages,
        "relationships": [
            {
                "spdxElementId": "SPDXRef-DOCUMENT",
                "relationshipType": "DESCRIBES",
                "relatedSpdxElement": item["SPDXID"],
            }
            for item in packages
        ],
    }
    destination = output / "sbom.spdx.json"
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return destination


def _write_multi_host_manifest(output: Path, tag_record: dict[str, str]) -> Path:
    local = json.loads((output / "local/clean-install/qualification.json").read_text())
    remote = json.loads((output / "remote-wheelhouse-qualification.json").read_text())
    payload = {
        "schema": "matrix.release_multi_host_manifest.v1",
        "status": "PASS",
        "tag": tag_record,
        "local": local,
        "remote_hosts": remote["hosts"],
    }
    destination = output / "multi-host-manifest.json"
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return destination


def run_gate(
    root: Path,
    output: Path,
    *,
    tag: str,
    environment: Path,
    allowed_signers: Path | None = None,
    skip_tests: bool = False,
    dry_run: bool = False,
    resume: bool = False,
) -> dict[str, object]:
    """Execute every release gate stage, stopping at the first failure."""

    root = root.resolve()
    output = output.expanduser().resolve()
    revision = _git(root, "rev-parse", "HEAD")
    plan = build_release_gate_plan(
        root,
        output,
        tag=tag,
        environment=environment.expanduser().resolve(),
        revision=revision,
        skip_tests=skip_tests,
    )
    if dry_run:
        return {
            "schema": RELEASE_GATE_SCHEMA,
            "status": "DRY_RUN",
            "tag": tag,
            "stages": [asdict(stage) for stage in plan],
        }
    _assert_clean_checkout(root)
    checkpoint_path = output / "release-gate-checkpoint.json"
    if output.exists() and any(output.iterdir()) and not resume:
        raise RuntimeError(f"release-gate output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint: dict[str, object] = {
        "schema": RELEASE_GATE_CHECKPOINT_SCHEMA,
        "tag": tag,
        "revision": revision,
        "environment": str(environment.expanduser().resolve()),
        "environment_sha256": _sha256(environment.expanduser().resolve()),
        "skip_tests": skip_tests,
        "stages": {},
    }
    if resume:
        if not checkpoint_path.is_file():
            raise RuntimeError(f"release-gate checkpoint is missing: {checkpoint_path}")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if (
            checkpoint.get("schema") != RELEASE_GATE_CHECKPOINT_SCHEMA
            or checkpoint.get("tag") != tag
            or checkpoint.get("revision") != revision
            or checkpoint.get("environment") != str(environment.expanduser().resolve())
            or checkpoint.get("environment_sha256")
            != _sha256(environment.expanduser().resolve())
            or checkpoint.get("skip_tests") != skip_tests
        ):
            raise RuntimeError("release-gate checkpoint does not match this gate invocation")
    checkpoint_stages = checkpoint["stages"]
    if not isinstance(checkpoint_stages, dict):
        raise RuntimeError("invalid release-gate checkpoint stages")
    stage_records = []
    stage_environment = _source_environment(root)
    for stage in plan:
        previous = checkpoint_stages.get(stage.name)
        if resume and _checkpoint_stage_valid(stage, previous):
            record = dict(previous)
            record["resumed"] = True
            stage_records.append(record)
            continue
        started = datetime.now(timezone.utc)
        try:
            subprocess.run(
                stage.command,
                cwd=root,
                env=stage_environment,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            checkpoint_stages[stage.name] = {
                "name": stage.name,
                "command": list(stage.command),
                "status": "FAILED",
                "returncode": exc.returncode,
                "elapsed_seconds": (datetime.now(timezone.utc) - started).total_seconds(),
                "artifacts": {},
            }
            _write_checkpoint(checkpoint_path, checkpoint)
            raise
        record = {
            "name": stage.name,
            "command": list(stage.command),
            "status": "PASS",
            "elapsed_seconds": (datetime.now(timezone.utc) - started).total_seconds(),
            "artifacts": _artifact_hashes(stage),
        }
        checkpoint_stages[stage.name] = record
        if stage.name == "compact_local_clean_install_evidence":
            local_install = next(
                item for item in plan if item.name == "local_clean_install"
            )
            local_record = checkpoint_stages.get(local_install.name)
            if isinstance(local_record, dict) and local_record.get("status") == "PASS":
                local_record["artifacts"] = _artifact_hashes(local_install)
        _write_checkpoint(checkpoint_path, checkpoint)
        stage_records.append(record)
    tag_record = _verify_tag(root, tag, allowed_signers)
    if tag_record["commit"] != _git(root, "rev-parse", "HEAD"):
        raise RuntimeError("release tag does not identify the checked-out commit")
    sbom = _spdx_from_wheelhouse(output, tag)
    multi_host = _write_multi_host_manifest(output, tag_record)
    evidence = {
        str(path.relative_to(output)): _sha256(path)
        for path in sorted(output.glob("**/*"))
        if path.is_file()
    }
    payload: dict[str, object] = {
        "schema": RELEASE_GATE_SCHEMA,
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag_record,
        "stages": stage_records,
        "sbom": {"path": sbom.name, "sha256": _sha256(sbom)},
        "multi_host_manifest": {
            "path": multi_host.name,
            "sha256": _sha256(multi_host),
        },
        "evidence_sha256": evidence,
    }
    report = output / "release-gate-report.json"
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--environment",
        type=Path,
        default=Path.home() / ".config/matrix/environment.json",
    )
    parser.add_argument("--allowed-signers", type=Path)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    payload = run_gate(
        root,
        arguments.output,
        tag=arguments.tag,
        environment=arguments.environment,
        allowed_signers=arguments.allowed_signers,
        skip_tests=arguments.skip_tests,
        dry_run=arguments.dry_run,
        resume=arguments.resume,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
