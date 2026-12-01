from __future__ import annotations

import numpy as np
import pytest
from types import SimpleNamespace

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_trinity.computed_cubic_job import (
    acquire_computed_cubic_job,
    acquire_computed_cubic_job_from_hessians,
    computed_cubic_job_from_dict,
    computed_cubic_job_to_dict,
)


def test_same_method_energy_gradient_qff_recovers_internal_cubic():
    reference = np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37)))
    b = np.asarray(((0.0, 0.0, -1.0, 0.0, 0.0, 1.0),))
    curvature = 0.4
    cubic = -0.12
    hessian = curvature * np.outer(b[0], b[0])
    reference_q = (reference[1, 2] - reference[0, 2]) / BOHR_TO_ANGSTROM

    def evaluate(xyz):
        q = (xyz[1, 2] - xyz[0, 2]) / BOHR_TO_ANGSTROM - reference_q
        return (
            0.5 * curvature * q**2 + cubic * q**3 / 6.0,
            ((curvature * q + 0.5 * cubic * q**2) * b).reshape((2, 3)),
        )

    job, qff = acquire_computed_cubic_job(
        symbols=("H", "H"),
        coordinates_angstrom=reference,
        masses_amu=np.asarray((1.008, 1.008)),
        cartesian_hessian=hessian,
        b_matrix_per_bohr=b,
        b_prime_per_bohr2=np.zeros((1, 6, 6)),
        evaluator=evaluate,
    )
    assert job.field.harmonic_internal[0, 0] == pytest.approx(curvature, rel=1e-7)
    assert job.field.cubic_internal[0, 0, 0] == pytest.approx(cubic, rel=1e-5)
    assert qff.diagnostics.fit_rank == qff.diagnostics.parameter_count

    payload = computed_cubic_job_to_dict(
        job,
        method="analytic H2 test potential",
        method_artifact_sha256="a" * 64,
        hessian_sha256="a" * 64,
        qff_result=qff,
    )
    restored = computed_cubic_job_from_dict(payload)
    np.testing.assert_allclose(restored.field.cubic_internal, job.field.cubic_internal)
    payload["acquisition_evidence"] = None
    with pytest.raises(ValueError, match="acquisition evidence"):
        computed_cubic_job_from_dict(payload)


def test_analytic_hessian_stencil_recovers_full_internal_cubic():
    reference = np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37)))
    b = np.asarray(((0.0, 0.0, -1.0, 0.0, 0.0, 1.0),))
    curvature, cubic = 0.4, -0.12
    hessian = curvature * np.outer(b[0], b[0])
    reference_q = (reference[1, 2] - reference[0, 2]) / BOHR_TO_ANGSTROM

    def evaluate(xyz):
        q = (xyz[1, 2] - xyz[0, 2]) / BOHR_TO_ANGSTROM - reference_q
        return SimpleNamespace(
            hessian_hartree_per_bohr2=(curvature + cubic * q) * np.outer(b[0], b[0])
        )

    job, evidence = acquire_computed_cubic_job_from_hessians(
        symbols=("H", "H"), coordinates_angstrom=reference,
        masses_amu=np.asarray((1.008, 1.008)),
        cartesian_hessian=hessian, b_matrix_per_bohr=b,
        b_prime_per_bohr2=np.zeros((1, 6, 6)), evaluator=evaluate,
    )
    assert job.field.cubic_internal[0, 0, 0] == pytest.approx(cubic, abs=1e-10)
    assert evidence["hessian_evaluations"] == 5
    assert evidence["step_relative_difference"] < 1e-10
    payload = computed_cubic_job_to_dict(
        job, method="analytic H2 test potential",
        method_artifact_sha256="a" * 64, hessian_sha256="a" * 64,
        acquisition_evidence=evidence,
    )
    computed_cubic_job_from_dict(payload)
