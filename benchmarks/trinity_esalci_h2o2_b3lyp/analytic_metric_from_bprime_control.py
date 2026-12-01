"""H2O2 ESALC-I G'' from analytic B' and only cached single-mode QM points.

The optional benchmark-only autograd package differentiates the explicit
rotation-invariant H2O2 internal coordinates; it is not a QM dependency.
"""

from __future__ import annotations

import json

import autograd.numpy as anp
from autograd import jacobian
import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_trinity.keymaker_esalci_gvpt2 import run_esalci_gvpt2_analytic_metric_protocol

from benchmarks.trinity_esalci_h2o2_b3lyp.analytic_dipole_control import (
    G16H2O2, ROOT, STEP,
)
from benchmarks.trinity_esalci_h2o2_b3lyp.compare import (
    MASSES, Z, align_eckart, compact, h2o2_chart,
)


REPORT = ROOT / "analytic_metric_from_bprime_control.json"


def internal_coordinates(flat):
    xyz = anp.reshape(flat, (4, 3))
    oo = xyz[1] - xyz[0]
    roo = anp.sqrt(anp.dot(oo, oo))
    ex = oo / roo
    oh1, oh2 = xyz[2] - xyz[0], xyz[3] - xyz[1]
    r1, r2 = anp.sqrt(anp.dot(oh1, oh1)), anp.sqrt(anp.dot(oh2, oh2))
    theta1 = anp.arccos(anp.dot(oh1, ex) / r1)
    theta2 = anp.arccos(-anp.dot(oh2, ex) / r2)
    ey = oh1 - anp.dot(oh1, ex) * ex
    ey /= anp.sqrt(anp.dot(ey, ey))
    ez = anp.cross(ex, ey)
    transverse2 = oh2 - anp.dot(oh2, ex) * ex
    phi = anp.arctan2(anp.dot(transverse2, ez), anp.dot(transverse2, ey))
    return anp.array((
        (r1 + r2) / anp.sqrt(2), (r1 - r2) / anp.sqrt(2), roo,
        (theta1 + theta2) / anp.sqrt(2),
        (theta1 - theta2) / anp.sqrt(2), phi,
    ))


def run() -> dict:
    previous = json.loads((ROOT / "comparison_single_mode.json").read_text())
    xyz = np.asarray(previous["optimized_geometry_angstrom"])
    geometry, frozen_b, _ = h2o2_chart(xyz)
    reference = align_eckart(xyz / BOHR_TO_ANGSTROM, xyz / BOHR_TO_ANGSTROM)
    backend = G16H2O2(reference)
    backend.reference_gradient = np.asarray(
        backend.point(backend.reference_xyz)["gradient"]).copy()
    b_function = jacobian(internal_coordinates)
    b_prime_function = jacobian(b_function)
    derivatives = {}

    def b_and_prime(s):
        key = np.ascontiguousarray(s).tobytes()
        if key not in derivatives:
            flat = geometry(s).reshape(-1)
            derivatives[key] = (
                np.asarray(b_function(flat)),
                np.asarray(b_prime_function(flat)),
            )
        return derivatives[key]

    b0 = b_and_prime(np.zeros(6))[0]
    b_residual = float(np.max(abs(b0 - frozen_b)))
    if b_residual > 1e-8:
        raise AssertionError("analytic B disagrees with frozen H2O2 chart")
    result = run_esalci_gvpt2_analytic_metric_protocol(
        atomic_numbers=Z, masses_amu=MASSES, frozen_esalci_b=frozen_b,
        geometry_at_s=geometry, evaluator=backend.evaluate,
        b_matrix_at_s=lambda s: b_and_prime(s)[0],
        b_prime_cartesian_at_s=lambda s: b_and_prime(s)[1],
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        max_quanta=2, max_states=30, resonance_policy="none",
    )
    with np.load(ROOT / "full_analytic_dipole_field.npz") as archive:
        reference_g2 = archive["esalci_metric_second_sonic"]
    g2_residual = float(np.max(abs(
        result.acquired.field.metric_second_sonic - reference_g2)))
    report = {
        "schema": "matrix.trinity.h2o2_analytic_metric_from_bprime.v1",
        "b_prime_source": "automatic differentiation of explicit H2O2 internal coordinate formula",
        "b_reference_residual": b_residual,
        "g2_max_residual_from_pair_metric": g2_residual,
        "new_g16_points": backend.new_points,
        "cached_g16_points": backend.cached_points,
        "distinct_g16_points": len(backend.memory),
        "metric_first_points": result.acquired.acquisition["metric_first_evaluations"],
        "hessian_points": result.acquired.acquisition["hessian_evaluations"],
        "spectrum": compact(result.gvpt2, result.spectrum, result.dipole_derivatives),
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    output = run()
    print(json.dumps({
        key: output[key] for key in (
            "b_reference_residual", "g2_max_residual_from_pair_metric",
            "new_g16_points", "cached_g16_points", "metric_first_points",
            "hessian_points",
        )
    } | {"oo_intensity_km_mol": output["spectrum"]["fundamental_ir_km_mol"][1]},
        indent=2))
