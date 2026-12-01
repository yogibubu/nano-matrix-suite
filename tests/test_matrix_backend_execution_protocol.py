from pathlib import Path

from matrix_pyscf import write_pyscf_point_input
from matrix_qm import (
    backend_method_name,
    backend_execution_contract,
    canonical_backend_name,
    load_backend_method_dialects,
    load_backend_execution_protocol,
)


def test_backend_execution_protocol_covers_all_approved_backends():
    protocol = load_backend_execution_protocol()
    assert tuple(protocol["backend_contracts"]) == (
        "gaussian",
        "orca",
        "molpro",
        "mrcc",
        "cfour",
        "xtb",
        "pyscf",
        "et",
        "psi4",
        "zaff",
        "external",
    )
    assert protocol["resource_contract"]["authorization_required"] is True
    assert protocol["resource_contract"]["implicit_defaults_allowed"] is False


def test_pyscf_writer_freezes_symmetry_and_density_fitting(tmp_path: Path):
    target = write_pyscf_point_input(
        tmp_path / "job.py",
        ["H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        method="HF",
        basis="sto-3g",
    )
    source = target.read_text(encoding="utf-8")
    assert "symmetry=True" in source
    assert "mf = mf.density_fit()" in source
    assert 'protocol_id = "matrix-qm-backend-execution-v2"' in source
    assert '"symmetry": "auto"' in source


def test_backend_aliases_and_resource_models_have_one_authority():
    assert canonical_backend_name("gdv32") == "gaussian"
    assert canonical_backend_name("g16") == "gaussian"
    assert backend_execution_contract("gdv")["resource_parallelism"] == "threads"
    assert backend_execution_contract("MRCC")["resource_parallelism"] == "processes"


def test_backend_method_dialect_atlas_translates_only_engine_spelling():
    atlas = load_backend_method_dialects()
    assert atlas["change_policy"] == "new_manifest_version_and_explicit_approval"
    assert backend_method_name("gdv", "PBE0") == "PBE1PBE"
    assert backend_method_name("g16", "PBE-0") == "PBE1PBE"
    assert backend_method_name("orca", "PBE0") == "PBE0"
    assert backend_method_name("gdv", "revDSDPBEP86D3") == "revDSDPBEP86D3"
