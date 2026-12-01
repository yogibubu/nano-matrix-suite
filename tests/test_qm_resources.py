from __future__ import annotations

import json
from pathlib import Path

import pytest

from matrix_core import (
    ExternalProgram,
    MachineLimits,
    MatrixEnvironment,
    RemoteMachine,
)
from matrix_qm import (
    BACKEND_CAPABILITIES,
    BasisSetRequest,
    BasisSetConfirmationRequired,
    acquire_basis_set,
    basis_set_availability,
    basis_format_for_backend,
    backend_capability_registry,
    basis_set_url,
    packaged_basis_set_path,
    packaged_basis_set_registry,
    qm_capability_registry_schema_path,
    qm_selection_schema_path,
    recommend_qm_backend,
    resolve_open_hf_sto3g_provider,
)


def _environment(*engines: str) -> MatrixEnvironment:
    return MatrixEnvironment(
        matrix_root="/matrix",
        projects_root="/projects",
        programs=(),
        local_limits=MachineLimits(),
        remote_machines=(
            RemoteMachine(
                "compute",
                "compute.example",
                engines=tuple(engines),
            ),
        ),
    )


def test_initialization_hf_fallback_selects_verified_open_provider(tmp_path):
    pyscf = tmp_path / "pyscf-python"
    pyscf.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    pyscf.chmod(0o755)
    commercial = tmp_path / "g16"
    commercial.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    commercial.chmod(0o755)
    environment = MatrixEnvironment(
        matrix_root="/matrix",
        projects_root="/projects",
        programs=(
            ExternalProgram("g16", "Gaussian 16", "qm", str(commercial), True),
            ExternalProgram("pyscf", "PySCF", "qm", str(pyscf), True),
        ),
        local_limits=MachineLimits(),
    )

    provider = resolve_open_hf_sto3g_provider(environment)

    assert provider.backend == "pyscf"
    assert provider.executable == str(pyscf)
    assert provider.method == "HF"
    assert provider.basis == "STO-3G"


def test_initialization_hf_fallback_never_selects_commercial_provider(tmp_path):
    commercial = tmp_path / "g16"
    commercial.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    commercial.chmod(0o755)
    environment = MatrixEnvironment(
        matrix_root="/matrix",
        projects_root="/projects",
        programs=(
            ExternalProgram("g16", "Gaussian 16", "qm", str(commercial), True),
        ),
        local_limits=MachineLimits(),
    )

    with pytest.raises(RuntimeError, match="open-source"):
        resolve_open_hf_sto3g_provider(environment)


def test_keymaker_selects_backend_from_method_derivative_and_configured_engines():
    environment = _environment("et", "molpro", "orca")

    energy = recommend_qm_backend(environment, method="CC3", derivative="energy")
    gradient = recommend_qm_backend(environment, method="CC3", derivative="gradient")

    assert energy.backend == "et"
    assert gradient.backend == "molpro"
    assert energy.explicit is False
    assert "best current MATRIX rank" in energy.reason
    assert next(item for item in gradient.candidates if item.backend == "et").analytic_gradient is False


def test_keymaker_preserves_an_explicit_compatible_backend():
    recommendation = recommend_qm_backend(
        _environment("orca", "gdv"),
        method="PBE0",
        derivative="gradient",
        requested_backend="orca",
    )

    assert recommendation.backend == "orca"
    assert recommendation.explicit is True
    assert "user selected" in recommendation.reason


def test_basis_exchange_serializer_is_backend_native_and_url_is_auditable():
    request = BasisSetRequest("def2-SVP", "orca", ("O", "H"), version="1")

    assert basis_format_for_backend("gdv") == "gaussian94"
    assert basis_format_for_backend("pyscf") == "psi4"
    url = basis_set_url(request)
    assert "/api/basis/def2-SVP/format/orca/" in url
    assert "elements=H%2CO" in url
    assert "version=1" in url
    with pytest.raises(ValueError, match="does not use"):
        basis_format_for_backend("xtb")


def test_basis_exchange_download_has_checksum_manifest_and_deterministic_cache(tmp_path):
    calls: list[str] = []

    def fetcher(url: str) -> bytes:
        calls.append(url)
        return b"! Basis Set Exchange\nNewGTO H\n"

    request = BasisSetRequest("def2-SVP", "orca", ("H", "O"))
    first = acquire_basis_set(request, tmp_path / "basis", fetcher=fetcher, confirmed=True)
    second = acquire_basis_set(request, tmp_path / "basis", fetcher=fetcher)

    assert Path(first.content_path).read_bytes().startswith(b"! Basis Set Exchange")
    manifest = json.loads(Path(first.manifest_path).read_text(encoding="utf-8"))
    assert manifest["schema"] == "matrix.keymaker.basis_set.v1"
    assert manifest["bse_format"] == "orca"
    assert manifest["sha256"] == first.sha256
    assert second.reused is True
    assert calls == [first.source_url]


def test_basis_exchange_formats_gaussian94_as_an_et_libint_basis(tmp_path):
    payload = b"! BSE\n\nH 0   \nS 1 1.00\n 1.0 1.0   \n****   \n\n"

    artifact = acquire_basis_set(
        BasisSetRequest("custom-H", "et", ("H",)),
        tmp_path,
        fetcher=lambda _url: payload,
        confirmed=True,
    )

    path = Path(artifact.content_path)
    assert path.name == "custom-H.g94"
    assert path.read_bytes() == b"! BSE\n\n****\nH 0\nS 1 1.00\n 1.0 1.0\n****\n"
    assert artifact.bse_format == "gaussian94"
    assert artifact.normalization == "et-libint-g94-v1"
    assert "/format/gaussian94/" in artifact.source_url


def test_basis_download_requires_confirmation_and_reports_local_availability(tmp_path):
    request = BasisSetRequest("def2-SVP", "orca", ("H",))

    with pytest.raises(BasisSetConfirmationRequired, match="confirm Basis Set Exchange"):
        acquire_basis_set(request, tmp_path, fetcher=lambda _url: b"basis")

    status = basis_set_availability(request, tmp_path)
    assert status["available"] is False
    assert status["download_confirmation_required"] is True
    assert "basissetexchange.org" in status["source_url"]


def test_packaged_3f12_minus_basis_has_aliases_and_frozen_checksum():
    registry = packaged_basis_set_registry()
    record = next(item for item in registry["basis_sets"] if item["name"] == "3F12-")
    canonical = packaged_basis_set_path("3F12-")

    assert packaged_basis_set_path("3F12red") == canonical
    assert packaged_basis_set_path("DPCS3") == canonical
    assert canonical.name == "3F12red.gbs"
    assert record["sha256"] == "82ae7c0786a63b0cc3dad44c54894ff3afc2afcedac6b1afa8177fe9345c499a"
    assert "-H     0" in canonical.read_text(encoding="utf-8")


def test_backend_suggestion_fails_instead_of_inventing_an_unconfigured_engine():
    with pytest.raises(RuntimeError, match="no configured MATRIX QM backend"):
        recommend_qm_backend(_environment(), method="CC3")


def test_registry_covers_every_configurable_qm_engine_and_marks_unvalidated_adapters():
    from matrix_core import PROGRAM_DEFINITIONS

    configured = {key for key, _label, category, _commands in PROGRAM_DEFINITIONS if category == "qm"}
    registry = {item.key: item for item in BACKEND_CAPABILITIES}

    assert configured <= set(registry)
    assert registry["psi4"].suggestible is False
    assert registry["et"].ecp_contract == "none"
    assert registry["xtb"].basis_contract == "fixed"

    serialized = backend_capability_registry()
    schema = json.loads(qm_capability_registry_schema_path().read_text(encoding="utf-8"))
    assert serialized["schema"] == schema["properties"]["schema"]["const"]
    assert {item["key"] for item in serialized["backends"]} == set(registry)


def test_exact_method_moves_to_another_backend_before_method_substitution():
    recommendation = recommend_qm_backend(
        _environment("et", "molpro"),
        method="CC3",
        derivative="gradient",
        requested_backend="et",
        derivative_policy="analytic",
    )

    assert recommendation.status == "alternative"
    assert recommendation.requires_confirmation is True
    assert recommendation.requested_method == "CC3"
    assert recommendation.alternatives[0].method == "CC3"
    assert recommendation.alternatives[0].backend == "molpro"
    assert "requires explicit scientific confirmation" in recommendation.reason


def test_keymaker_suggests_nearby_method_when_only_backend_lacks_combination():
    recommendation = recommend_qm_backend(
        _environment("et"),
        method="CC3",
        derivative="gradient",
        requested_backend="et",
        derivative_policy="analytic",
    )

    assert recommendation.status == "alternative"
    assert recommendation.method == "CCSD"
    assert recommendation.backend == "et"
    assert recommendation.alternatives[0].method == "CCSD"
    assert recommendation.alternatives[0].derivative_support == "analytic"
    assert recommendation.requires_confirmation is True


def test_numerical_derivative_is_exact_resolution_only_when_policy_allows_it():
    recommendation = recommend_qm_backend(
        _environment("et"),
        method="CC3",
        derivative="gradient",
        derivative_policy="allow-numerical",
    )

    assert recommendation.status == "exact"
    assert recommendation.backend == "et"
    assert recommendation.method == "CC3"
    assert recommendation.requires_confirmation is False
    selected = next(item for item in recommendation.candidates if item.backend == "et")
    assert selected.derivative_support == "numerical"


def test_prefer_analytic_keeps_exact_numerical_method_but_suggests_analytic_method():
    recommendation = recommend_qm_backend(
        _environment("et"), method="CC3", derivative="gradient"
    )

    assert recommendation.status == "exact"
    assert recommendation.method == "CC3"
    assert recommendation.backend == "et"
    assert recommendation.alternatives[0].method == "CCSD"
    assert recommendation.alternatives[0].backend == "et"
    assert "analytical alternative" in recommendation.reason


def test_ecp_requirement_excludes_backend_without_verified_ecp_contract():
    recommendation = recommend_qm_backend(
        _environment("et", "g16"),
        method="HF",
        derivative="gradient",
        require_ecp=True,
    )

    assert recommendation.backend == "g16"
    assert recommendation.ecp_required is True
    assert next(item for item in recommendation.candidates if item.backend == "et").ecp_contract == "none"


def test_qm_selection_v1_schema_freezes_confirmation_boundary():
    schema = json.loads(qm_selection_schema_path().read_text(encoding="utf-8"))

    assert schema["properties"]["schema"]["const"] == "matrix.keymaker.qm_selection.v1"
    assert set(schema["properties"]["status"]["enum"]) == {"exact", "alternative"}
    assert "requires_confirmation" in schema["required"]
