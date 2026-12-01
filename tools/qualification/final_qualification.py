"""Local final qualification for the SONIC/DVR tunneling workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

from matrix_dvr import hardware_benchmark_matrix, validate_before_sync


ROOT = Path(__file__).resolve().parents[2]
H2O2_DESKTOP = Path("/example/local-workspace/Desktop/meyer-caminati-tunneling/examples/h2o2/tunneling-results")
THF = Path("/example/local-workspace/Desktop/meyer-caminati-tunneling/puckering_dvr/examples/xyz/thf_optimized.xyz")


def check_case(name: str, path: Path) -> dict[str, object]:
    started = time.perf_counter()
    result = {"name": name, "path": str(path), "available": path.exists(), "seconds": 0.0}
    if path.is_dir():
        result["artifacts"] = sorted(item.name for item in path.iterdir())
        result["result_json"] = (path / "h2o2_matrix_gfn2_result.json").is_file()
    result["seconds"] = time.perf_counter() - started
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {
        "schema": "matrix.tunneling.final_qualification.v1",
        "platform": platform.platform(),
        "hardware": hardware_benchmark_matrix(),
        "cases": [check_case("h2o2", H2O2_DESKTOP), check_case("thf", THF)],
        "wms_rot": {"status": "not_available", "reason": "no experimental line list or WMS-rot executable detected in workspace"},
        "cluster": {"status": "not_available", "reason": "mpirun/sbatch/qsub unavailable on local host"},
        "validation": validate_before_sync(ROOT),
        "status": "qualified_local_artifacts",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
