from pathlib import Path
import json
import os
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in sorted((ROOT / "packages").glob("*/src"))]

from matrix_link import (  # noqa: E402
    OptimizerSettings,
    optimize_geometry,
    optimizer_result_to_json,
    pcs2_molpro_backend,
    pcs_mrcc_backend,
    pcs_orca_backend,
    ppcs2_molpro_backend,
    ppcs2_mrcc_backend,
)
from matrix_orca import hessian_input_from_orca_hessian_file  # noqa: E402
from matrix_core import (  # noqa: E402
    CalculationResources,
    authorize_calculation_launch,
    build_calculation_launch_plan,
    write_calculation_authorization_bundle,
)


def main() -> None:
    base = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    backend_name = sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    hessian_path = base.with_suffix(".hess")
    hessian = np.asarray(hessian_input_from_orca_hessian_file(hessian_path).cartesian_hessian, dtype=float)
    factories = {
        "pcs2-orca": lambda: pcs_orca_backend(executable=os.environ.get("MATRIX_ORCA_EXE", "orca"), processors=4, memory_gb=8, timeout=3600),
        "ppcs2-orca": lambda: pcs_orca_backend(executable=os.environ.get("MATRIX_ORCA_EXE", "orca"), processors=4, memory_gb=8, timeout=3600, coupled_cluster_approximation="dlpno"),
        "pcs2-mrcc": lambda: pcs_mrcc_backend(executable=os.environ.get("MATRIX_MRCC_EXE", "dmrcc"), processors=4, memory_gb=8, timeout=3600),
        "ppcs2-mrcc": lambda: ppcs2_mrcc_backend(executable=os.environ.get("MATRIX_MRCC_EXE", "dmrcc"), processors=4, memory_gb=8, timeout=3600),
        "pcs2-molpro": lambda: pcs2_molpro_backend(executable=os.environ.get("MATRIX_MOLPRO_EXE", "molpro"), processors=4, memory_gb=8, timeout=3600),
        "ppcs2-molpro": lambda: ppcs2_molpro_backend(executable=os.environ.get("MATRIX_MOLPRO_EXE", "molpro"), processors=4, memory_gb=8, timeout=3600),
    }
    source = base
    plan = build_calculation_launch_plan(
        backend=f"LINK/{backend_name}", input_path=source,
        command=(backend_name,), resources=CalculationResources(1, 4, 8.0, 1),
        workdir=out,
    )
    auth = authorize_calculation_launch(plan, approved_plan_sha256=plan.sha256, authorized_by="user")
    bundle = write_calculation_authorization_bundle(out / "calculation-authorization.json", plan, auth)
    os.environ["MATRIX_CALCULATION_AUTHORIZATION_BUNDLE"] = str(bundle)
    result = optimize_geometry(
        source, run_dir=out, backend=factories[backend_name](),
        coordinate_kind="cartesian", allow_non_sonic_coordinates=True,
        initial_hessian=hessian,
        initial_hessian_source="B3LYP/6-31G* ORCA Hessian",
        settings=OptimizerSettings(max_steps=30, resume=True), timeout=43200,
    )
    (out / "result.json").write_text(json.dumps(optimizer_result_to_json(result), indent=2) + "\n")
    print(json.dumps({"backend": backend_name, "status": result.status, "out": str(out)}))


if __name__ == "__main__":
    main()
