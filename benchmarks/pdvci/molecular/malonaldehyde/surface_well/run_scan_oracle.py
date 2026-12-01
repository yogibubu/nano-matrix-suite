"""Run the malonaldehyde constrained optimizations on Oracle."""

from __future__ import annotations

import json
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


WORK = Path(__file__).resolve().parent
EXECUTABLE = "/example/compute-workspace/matrix/bin/gdv32run"


def run_one(point: dict) -> dict:
    label = point["label"]
    log = WORK / f"{label}.log"
    if log.exists() and "Normal termination of Gaussian" in log.read_text(errors="replace"):
        return {"label": label, "status": "cached"}
    with (WORK / f"{label}.stdout").open("w") as output:
        result = subprocess.run(
            (EXECUTABLE, f"{label}.gjf"),
            cwd=WORK,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=1800,
            check=False,
        )
    content = log.read_text(errors="replace") if log.exists() else ""
    good = result.returncode == 0 and "Normal termination of Gaussian" in content
    good &= "Optimization completed" in content
    return {"label": label, "status": "complete" if good else "failed",
            "returncode": result.returncode}


def main() -> None:
    if "oracle" not in socket.gethostname().lower():
        raise RuntimeError("electronic acquisition must run on Oracle")
    points = json.loads((WORK / "grid.json").read_text())["points"]
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run_one, point): point for point in points}
        for future in as_completed(futures):
            record = future.result()
            results.append(record)
            print(record, flush=True)
    (WORK / "status.json").write_text(json.dumps(results, indent=2) + "\n")
    if any(record["status"] == "failed" for record in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
