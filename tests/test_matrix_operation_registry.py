from matrix_core.operation_registry import (
    OPERATION_REGISTRY_SCHEMA,
    operation_contract,
    operation_registry_issues,
    operation_registry_payload,
    operation_registry_schema_path,
)
from matrix_core.suite_registry import (
    suite_registry_issues,
    suite_registry_payload,
    suite_registry_schema_path,
)


def test_every_operation_has_one_valid_owner() -> None:
    assert operation_registry_issues() == ()
    payload = operation_registry_payload()
    assert payload["schema"] == OPERATION_REGISTRY_SCHEMA
    assert payload["operation_count"] == len(payload["owner_index"])
    assert operation_registry_schema_path().is_file()


def test_key_boundaries_have_canonical_owners() -> None:
    assert operation_contract("execution-routing").owner_package == "matrix-core"
    assert operation_contract("switch").owner_package == "matrix-switch"
    assert operation_contract("oracle").owner_package == "matrix-oracle"
    assert operation_contract("qm").owner_package == "matrix-qm"
    assert operation_contract("architect").owner_package == "matrix-architect"
    assert operation_contract("zaff").owner_package == "matrix-zaff"
    assert operation_contract("keymaker").owner_package == "matrix-gui"


def test_suite_registry_joins_tools_to_canonical_operations() -> None:
    assert suite_registry_issues() == ()
    payload = suite_registry_payload()
    rows = {row["tool"]: row for row in payload["operations"]}
    assert rows["import"]["owner_package"] == "matrix-switch"
    assert rows["gicforge"]["owner_package"] == "matrix-smith"
    assert rows["qm_adapters"]["owner_package"] == "matrix-qm"
    assert rows["gui"]["owner_package"] == "matrix-gui"
    assert suite_registry_schema_path().is_file()
