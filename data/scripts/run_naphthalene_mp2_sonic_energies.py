"""Acquire a true numerical MP2 diagonal Hessian along production SONIC coordinates.

The PBE0 Cartesian Hessian is used only to adapt the displacement lengths around
the independently calibrated MP2 central step.  Every reported MP2 curvature is
formed exclusively from the central, plus, and minus MP2 energies.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

import numpy as np


SOURCE = Path(os.environ.get("MATRIX_SOURCE", "/example/compute-workspace/nano-MATRIX"))
sys.path[:0] = [str(path) for path in sorted((SOURCE / "packages").glob("*/src"))]

from matrix_chem import preprocess_to_enriched_xyz, read_xyzin_geometry, write_validation_section
from matrix_fragments import write_fragment_build_section
from matrix_gaussian.parsers import read_gaussian_log_cartesian_hessian, summarize_gaussian_log
from matrix_link import GeometryEvaluationService, OptimizerSettings, QMScanBackend
from matrix_link import coordinate_model_from_xyzin
from matrix_numerics import scalar_finite_difference
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_smith import is_total_symmetric_irrep, read_gic_definition_from_xyzin
from matrix_smith import write_gicforge_build_sections


BOHR_TO_ANGSTROM = 0.529177210903
BASE_CARTESIAN_STEP_BOHR = 0.00755890450183
ADAPTIVE_FACTOR_MIN = 0.5
ADAPTIVE_FACTOR_MAX = 2.0
PROBE_Q = 1.0e-5
WORKERS = 4
BACKEND_PROCESSORS = 8
BACKEND_MEMORY_GB = 64

ROOT = Path(
    "/example/compute-workspace/nano-MATRIX/one-link-jobs/"
    "naphthalene-mp2-sonic-energy-hessian-20260914-corrected-frame"
)
SOURCE_XYZ = Path(
    "/example/compute-workspace/nano-MATRIX/one-link-jobs/"
    "naphthalene-pbe0-mp2-frequencies-20260913/naphthalene.xyz"
)
PBE0_LOG = Path(
    "/example/compute-workspace/nano-MATRIX/one-link-jobs/"
    "naphthalene-pbe0-mp2-frequencies-20260913/"
    "pbe0-def2-svp/pbe0-def2-svp.log"
)
BASIS = Path(
    "/example/compute-workspace/nano-MATRIX/one-link-jobs/method-step-calibration/"
    "may-cc-pV(T+d)Z.gbs"
)
GDV = "/example/compute-workspace/gaussian_versions/gdv.j32/gdv/gdv"


def _frame_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_centered = source - source.mean(axis=0)
    target_centered = target - target.mean(axis=0)
    left, _singular, right_transposed = np.linalg.svd(
        source_centered.T @ target_centered
    )
    correction = np.eye(3)
    if np.linalg.det(left @ right_transposed) < 0.0:
        correction[-1, -1] = -1.0
    rotation = left @ correction @ right_transposed
    if np.linalg.det(rotation) < 0.0:
        raise ValueError("frame alignment produced an improper transformation")
    if np.max(np.abs(source_centered @ rotation - target_centered)) > 1.0e-6:
        raise ValueError("PBE0 and SONIC reference geometries are not rigidly equivalent")
    return rotation


def _prepare_contract() -> Path:
    ROOT.mkdir(parents=True, exist_ok=True)
    source_lines = SOURCE_XYZ.read_text(encoding="utf-8").splitlines()
    atom_count = int(source_lines[0])
    symbols = [line.split()[0] for line in source_lines[2 : 2 + atom_count]]
    coordinates = np.asarray(
        summarize_gaussian_log(PBE0_LOG).last_orientation.coordinates_angstrom,
        dtype=float,
    )
    xyz = ROOT / "naphthalene-pbe0-standard-orientation.xyz"
    xyz.write_text(
        "\n".join(
            [str(atom_count), "Naphthalene PBE0 reference geometry"]
            + [
                f"{symbol:2s} {point[0]: .12f} {point[1]: .12f} {point[2]: .12f}"
                for symbol, point in zip(symbols, coordinates, strict=True)
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = ROOT / "naphthalene-production-soop.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        fragment_context="minimum",
        out_of_plane_model="soop",
    )
    if definition.rank != definition.target_rank:
        raise RuntimeError(
            f"production SONIC contract is rank deficient: "
            f"{definition.rank}/{definition.target_rank}"
        )
    return xyzin


def main() -> None:
    xyzin = _prepare_contract()
    definition = read_gic_definition_from_xyzin(xyzin)
    labels = tuple(str(gic.name or gic.identifier) for gic in definition.gics)
    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        coordinates=labels,
        task_regime="MINIMUM",
    )
    geometry = read_xyzin_geometry(xyzin)
    reference = np.asarray(geometry.coordinates_angstrom, dtype=float)
    backend = QMScanBackend(
        name="gdv",
        route="MP2(FC)/Gen",
        method="MP2(FC)",
        basis="may-cc-pV(T+d)Z",
        basis_file=BASIS,
        executable=GDV,
        processors=BACKEND_PROCESSORS,
        memory_gb=BACKEND_MEMORY_GB,
        # These are scalar-energy finite differences.  Use a dedicated tight
        # SCF contract; gradients/Hessians follow a separate frame-aware path.
        gradient_mode="energy",
        finite_difference_energy_scf_tight=True,
        gaussian_native_checkpoint_restart=True,
        restart_reuse_for_displacements=True,
    )
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=ROOT / "evaluation-service",
        coordinate_model=model,
        backend=backend,
        timeout=7200.0,
        settings=OptimizerSettings(
            freeze_inactive_sonic=False,
            symmetrize_analytic_gradients=False,
            resume=True,
            coordinate_parallel_workers=WORKERS,
        ),
    )
    zero = np.zeros(len(labels), dtype=float)
    service.initialize_coordinate_projector(zero, reference)

    # Gaussian's printed Cartesian force constants and the archive geometry
    # used by this parser are already expressed in the same input frame.  The
    # visible ``Standard orientation`` block is only a display orientation;
    # rotating the force constants from it applies a second, spurious frame
    # transformation and corrupts the SONIC curvature calibration.
    pbe0_hessian = np.asarray(read_gaussian_log_cartesian_hessian(PBE0_LOG), dtype=float)

    tangent_norms = []
    physical_curvatures = []
    for index in range(len(labels)):
        probe = zero.copy()
        probe[index] = PROBE_Q
        displaced = service.coordinates_from_q(probe)
        tangent = ((displaced - reference) / BOHR_TO_ANGSTROM).reshape(-1) / PROBE_Q
        norm = float(np.linalg.norm(tangent))
        if norm <= 1.0e-12:
            raise RuntimeError(f"SONIC coordinate {index + 1} has a null Cartesian tangent")
        unit = tangent / norm
        tangent_norms.append(norm)
        physical_curvatures.append(float(unit @ pbe0_hessian @ unit))

    positive = np.maximum(np.abs(np.asarray(physical_curvatures)), 1.0e-10)
    curvature_reference = float(np.median(positive))
    adaptive_factors = np.clip(
        (curvature_reference / positive) ** 0.25,
        ADAPTIVE_FACTOR_MIN,
        ADAPTIVE_FACTOR_MAX,
    )
    target_steps_bohr = BASE_CARTESIAN_STEP_BOHR * adaptive_factors
    q_steps = target_steps_bohr / np.asarray(tangent_norms)

    points: list[tuple[str, np.ndarray, int | None, int]] = [("center", zero.copy(), None, 0)]
    point_metadata: dict[str, dict[str, object]] = {}
    for index, (gic, q_step, target_step) in enumerate(
        zip(definition.gics, q_steps, target_steps_bohr, strict=True)
    ):
        for sign, suffix in ((-1, "minus"), (1, "plus")):
            displacement = zero.copy()
            displacement[index] = sign * float(q_step)
            key = f"q{index + 1:03d}-{suffix}"
            realized = service.coordinates_from_q(displacement)
            actual_step = float(
                np.linalg.norm((realized - reference).reshape(-1)) / BOHR_TO_ANGSTROM
            )
            points.append((key, displacement, index, sign))
            point_metadata[key] = {
                "coordinate_index_1based": index + 1,
                "coordinate_label": labels[index],
                "family": str(gic.family),
                "irrep": str(gic.irrep),
                "sign": sign,
                "q_step": float(q_step),
                "target_cartesian_step_bohr": float(target_step),
                "actual_cartesian_step_bohr": actual_step,
            }

    plan = {
        "protocol": "true numerical MP2 diagonal curvatures in production SONIC",
        "molecule": "naphthalene",
        "point_group": str(definition.point_group),
        "coordinate_count": len(labels),
        "energy_point_count": len(points),
        "stencil": "central two-sided for every SONIC coordinate",
        "off_diagonal_source": "not evaluated in this campaign",
        "step_model": {
            "central_cartesian_step_bohr": BASE_CARTESIAN_STEP_BOHR,
            "curvature_source": "PBE0/def2-SVP analytic Cartesian Hessian",
            "curvature_role": "step selection only",
            "factor": "(median(abs(kappa))/abs(kappa_i))**0.25",
            "factor_bounds": [ADAPTIVE_FACTOR_MIN, ADAPTIVE_FACTOR_MAX],
        },
        "resources_per_point": {
            "processors": BACKEND_PROCESSORS,
            "memory_gb": BACKEND_MEMORY_GB,
        },
        "parallel_points": WORKERS,
        "coordinates": [
            {
                "index_1based": index + 1,
                "label": labels[index],
                "family": str(gic.family),
                "irrep": str(gic.irrep),
                "totally_symmetric": bool(
                    is_total_symmetric_irrep(definition.point_group, str(gic.irrep))
                ),
                "pbe0_physical_curvature_hartree_per_bohr2": physical_curvatures[index],
                "q_step": float(q_steps[index]),
                "target_cartesian_step_bohr": float(target_steps_bohr[index]),
            }
            for index, gic in enumerate(definition.gics)
        ],
        "points": point_metadata,
    }
    (ROOT / "numerical-sonic-plan.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"contract={definition.point_group} rank={definition.rank}/{definition.target_rank} "
        f"coordinates={len(labels)} points={len(points)}",
        flush=True,
    )

    partial_path = ROOT / "energies.partial.json"
    existing = json.loads(partial_path.read_text(encoding="utf-8")) if partial_path.is_file() else {}
    if "center" in existing:
        energies = {str(key): float(value) for key, value in existing.items()}
    else:
        center = service.evaluate(zero, tag="mp2-sonic-center", requested_properties=("energy",))
        service.accept_electronic_state(center)
        energies = {"center": float(center.result.energy_hartree)}
    (ROOT / "energies.partial.json").write_text(
        json.dumps(energies, indent=2) + "\n", encoding="utf-8"
    )

    def evaluate(item: tuple[str, np.ndarray, int | None, int]):
        key, displacement, _index, _sign = item
        result = service.evaluate(
            displacement,
            tag=f"mp2-sonic-{key}",
            requested_properties=("energy",),
        )
        return key, float(result.result.energy_hartree)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        pending = [item for item in points[1:] if item[0] not in energies]
        print(f"resume_existing={len(energies)} pending={len(pending)}", flush=True)
        futures = {executor.submit(evaluate, item): item[0] for item in pending}
        for completed, future in enumerate(as_completed(futures), start=1):
            key, energy = future.result()
            energies[key] = energy
            (ROOT / "energies.partial.json").write_text(
                json.dumps(energies, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(f"completed={completed}/{len(points) - 1} point={key}", flush=True)

    curvatures = []
    for index, q_step in enumerate(q_steps):
        minus = energies[f"q{index + 1:03d}-minus"]
        plus = energies[f"q{index + 1:03d}-plus"]
        estimate = scalar_finite_difference(
            energies["center"],
            plus,
            float(q_step),
            minus_energy=minus,
            minus_step=float(q_step),
        )
        curvatures.append(float(estimate.curvature))
    result = {
        **plan,
        "energies_hartree": energies,
        "mp2_numerical_diagonal_curvatures_hartree_per_sonic_unit2": curvatures,
        "analytic_MP2_hessian_used": False,
    }
    (ROOT / "numerical-sonic-result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(f"result={ROOT / 'numerical-sonic-result.json'}", flush=True)


if __name__ == "__main__":
    main()
