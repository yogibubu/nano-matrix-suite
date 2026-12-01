from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from tools.audit.check_native_numerical_parity import (
    NATIVE_NUMERICAL_PARITY_SCHEMA,
    collect_remote_probe,
    compare_snapshots,
    local_probe,
)


def test_native_numerical_probe_exercises_all_required_extensions() -> None:
    payload = local_probe()

    assert payload["schema"] == NATIVE_NUMERICAL_PARITY_SCHEMA
    assert set(payload["kernels"]) == {
        "matrix_chem",
        "matrix_link",
        "matrix_mifune",
        "matrix_zaff",
    }
    assert payload["kernels"]["matrix_zaff"]["pair_count"] == 3


def test_native_numerical_comparison_enforces_tolerance() -> None:
    reference = local_probe()
    close = deepcopy(reference)
    close["kernels"]["matrix_zaff"]["energy"] += 1.0e-13
    report = compare_snapshots({"left": reference, "right": close})
    assert report["status"] == "PASS"

    far = deepcopy(reference)
    far["kernels"]["matrix_zaff"]["energy"] += 1.0e-7
    report = compare_snapshots({"left": reference, "right": far})
    assert report["status"] == "MISMATCH"
    comparison = report["comparisons"]["left__right"]
    assert comparison["maximum_absolute_difference"] == pytest.approx(1.0e-7)


def test_remote_probe_uses_qualified_clean_install_interpreter() -> None:
    machine = SimpleNamespace(host="worker", remote_root="~/source")
    expected = {"schema": NATIVE_NUMERICAL_PARITY_SCHEMA, "kernels": {}}

    def runner(command, **kwargs):
        assert "/qualified/venv/bin/python" in command[-1]
        assert "runtime_venv" not in command[-1]
        return SimpleNamespace(returncode=0, stdout=json.dumps(expected), stderr="")

    assert (
        collect_remote_probe(
            machine,
            runner,
            python_executable="/qualified/venv/bin/python",
        )
        == expected
    )
