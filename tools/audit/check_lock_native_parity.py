#!/usr/bin/env python3
"""Deterministic numerical parity check for compiled LOCK kernels."""

from __future__ import annotations

import json
from importlib import import_module
import platform

import numpy as np


def main() -> int:
    from matrix_rovib import variational_rovibronic_matvec, wigner_3j_doubled
    _lock_native = import_module("matrix_rovib._lock_native")

    terms = (
        (0.75 + 0.0j, (
            np.asarray([[1.0, 0.2], [0.2, -0.4]], dtype=complex),
            np.asarray([[0.3, -0.1j], [0.1j, 0.8]], dtype=complex),
        )),
        (-0.25 + 0.0j, (
            np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
            np.eye(2, dtype=complex),
        )),
    )
    vector = np.asarray([0.2 + 0.1j, -0.5, 0.7j, 1.2 - 0.3j], dtype=complex)
    python_result = variational_rovibronic_matvec(terms, vector, backend="python")
    native_result = variational_rovibronic_matvec(terms, vector, backend="compiled")
    maximum = float(np.max(np.abs(python_result - native_result)))
    vectors = np.column_stack((vector, vector.conj(), 0.5 * vector))
    native_batch = np.asarray(_lock_native.kronecker_sum_matvec(terms, vectors))
    python_batch = np.column_stack(
        [variational_rovibronic_matvec(terms, column, backend="python") for column in vectors.T]
    )
    batch_maximum = float(np.max(np.abs(python_batch - native_batch)))
    wigner_python = float(wigner_3j_doubled(2, 2, 0, 0, 0, 0))
    wigner_native = float(_lock_native.wigner_3j_doubled(2, 2, 0, 0, 0, 0))
    wigner_error = abs(wigner_python - wigner_native)
    tolerance = 5.0e-13
    payload = {
        "schema": "matrix.lock.native_parity.v1",
        "status": "PASS" if max(maximum, batch_maximum, wigner_error) <= tolerance else "FAIL",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "build": dict(_lock_native.build_info()),
        "maximum_kronecker_error": maximum,
        "maximum_batched_kronecker_error": batch_maximum,
        "wigner_error": wigner_error,
        "tolerance": tolerance,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
