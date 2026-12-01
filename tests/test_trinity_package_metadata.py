"""The umbrella contract identifies its canonical owner and supporting solvers."""

from matrix_core.operation_registry import operation_contract
from matrix_core.tool_contracts import tool_contract


def test_trinity_package_metadata_includes_canonical_owner_and_supporting_packages():
    contract = tool_contract("trinity")
    packages = tuple(part.strip() for part in contract.current_package.split("/"))

    assert packages == ("matrix-trinity", "matrix-gf", "matrix-dvr", "matrix-vpt2-vci")
    assert operation_contract(contract.operation_key).owner_package == packages[0]
    assert contract.to_dict()["current_package"] == contract.current_package
