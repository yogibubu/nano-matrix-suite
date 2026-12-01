#!/usr/bin/env python3
"""Run the H2O/H2S PCS2/PPCS2 cross-backend validation campaign."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("MATRIX_CAMPAIGN_PYTHON", sys.executable))
DRIVER = ROOT / "validation" / "run_composite_validation.py"
REFERENCES = ROOT / "validation" / "references"
BACKENDS = (
    "pcs2-orca",
    "ppcs2-orca",
    "pcs2-mrcc",
    "ppcs2-mrcc",
    "pcs2-molpro",
    "ppcs2-molpro",
)
MOLECULES = ("h2o", "h2s")
PRINT_LOCK = Lock()


def _already_complete(output: Path) -> bool:
    result = output / "result.json"
    if not result.is_file():
        return False
    try:
        return json.loads(result.read_text()).get("status") == "converged"
    except (OSError, json.JSONDecodeError):
        return False


def _run_case(campaign: Path, molecule: str, backend: str) -> dict[str, object]:
    name = f"{molecule}-{backend}"
    output = campaign / name
    output.mkdir(parents=True, exist_ok=True)
    if _already_complete(output):
        return {"case": name, "returncode": 0, "status": "already_converged"}
    command = (
        str(PYTHON),
        str(DRIVER),
        str(REFERENCES / f"{molecule}.xyz"),
        str(output),
        backend,
    )
    with (output / "launcher.log").open("a", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    status = "finished" if completed.returncode == 0 else "failed"
    return {"case": name, "returncode": completed.returncode, "status": status}


def main() -> None:
    campaign = Path(sys.argv[1]).resolve()
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    selected_backends = tuple(sys.argv[3:]) or BACKENDS
    unknown = tuple(name for name in selected_backends if name not in BACKENDS)
    if unknown:
        raise SystemExit(f"unsupported campaign backend(s): {', '.join(unknown)}")
    campaign.mkdir(parents=True, exist_ok=True)
    jobs = [
        (molecule, backend)
        for molecule in MOLECULES
        for backend in selected_backends
    ]
    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_run_case, campaign, molecule, backend): (molecule, backend)
            for molecule, backend in jobs
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            with PRINT_LOCK:
                print(json.dumps(result), flush=True)
                (campaign / "campaign-status.json").write_text(
                    json.dumps(sorted(results, key=lambda item: str(item["case"])), indent=2)
                    + "\n"
                )


if __name__ == "__main__":
    main()
