#!/usr/bin/env python3
"""Run one real PCS2/PPCS2 composite point for backend validation."""

from __future__ import annotations

from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(path) for path in sorted((ROOT / "packages").glob("*/src"))]

from matrix_chem.xyzin_geometry import read_xyzin_geometry  # noqa: E402
from matrix_core import (  # noqa: E402
    CalculationResources,
    authorize_calculation_launch,
    build_calculation_launch_plan,
    write_calculation_authorization_bundle,
)
from matrix_link import (  # noqa: E402
    ScanPoint,
    pcs2_molpro_backend,
    pcs_mrcc_backend,
    pcs_orca_backend,
    ppcs2_molpro_backend,
    ppcs2_mrcc_backend,
    run_qm_scan_points,
)
from matrix_link.scan import point_result_to_json  # noqa: E402


def main() -> None:
    source = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    backend_name = sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    factories = {
        "pcs2-orca": lambda: pcs_orca_backend(
            executable=os.environ.get("MATRIX_ORCA_EXE", "orca"),
            processors=4,
            memory_gb=8,
            timeout=3600,
        ),
        "ppcs2-orca": lambda: pcs_orca_backend(
            executable=os.environ.get("MATRIX_ORCA_EXE", "orca"),
            processors=4,
            memory_gb=8,
            timeout=3600,
            coupled_cluster_approximation="dlpno",
        ),
        "pcs2-mrcc": lambda: pcs_mrcc_backend(
            executable=os.environ.get("MATRIX_MRCC_EXE", "dmrcc"),
            processors=4,
            memory_gb=8,
            timeout=3600,
        ),
        "ppcs2-mrcc": lambda: ppcs2_mrcc_backend(
            executable=os.environ.get("MATRIX_MRCC_EXE", "dmrcc"),
            processors=4,
            memory_gb=8,
            timeout=3600,
        ),
        "pcs2-molpro": lambda: pcs2_molpro_backend(
            executable=os.environ.get("MATRIX_MOLPRO_EXE", "molpro"),
            processors=4,
            memory_gb=8,
            timeout=3600,
        ),
        "ppcs2-molpro": lambda: ppcs2_molpro_backend(
            executable=os.environ.get("MATRIX_MOLPRO_EXE", "molpro"),
            processors=4,
            memory_gb=8,
            timeout=3600,
        ),
    }
    geometry = read_xyzin_geometry(source)
    point = ScanPoint(
        index=0,
        displacement=0.0,
        coordinates_angstrom=geometry.coordinates_angstrom,
    )
    plan = build_calculation_launch_plan(
        backend=f"LINK/{backend_name}",
        input_path=source,
        command=(backend_name, "single-point-validation"),
        resources=CalculationResources(1, 4, 8.0, 1),
        workdir=out,
    )
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
        authorized_by="user",
    )
    bundle = write_calculation_authorization_bundle(
        out / "calculation-authorization.json", plan, authorization
    )
    os.environ["MATRIX_CALCULATION_AUTHORIZATION_BUNDLE"] = str(bundle)
    result = run_qm_scan_points(
        source,
        (point,),
        factories[backend_name](),
        run_dir=out,
    )[0]
    (out / "result.json").write_text(
        json.dumps(point_result_to_json(result), indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "backend": backend_name,
                "status": result.status,
                "energy_hartree": result.energy_hartree,
                "out": str(out),
            }
        )
    )


if __name__ == "__main__":
    main()
