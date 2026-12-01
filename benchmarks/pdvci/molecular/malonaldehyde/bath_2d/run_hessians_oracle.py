"""Run independent transverse bath Hessians on Oracle and format checkpoints."""

from __future__ import annotations

import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


HERE = Path(__file__).resolve().parent
GDV = "/example/compute-workspace/matrix/bin/gdv32run"
FORMCHK = "/example/compute-workspace/gaussian_versions/gdv.j32/gdv/formchk"


def run_one(path: Path) -> tuple[str, bool]:
    stem = path.stem
    log = HERE / f"{stem}.log"
    if not log.exists() or "Normal termination of Gaussian" not in log.read_text(errors="replace"):
        with (HERE / f"{stem}.stdout").open("w") as output:
            subprocess.run((GDV, path.name), cwd=HERE, stdout=output,
                           stderr=subprocess.STDOUT, timeout=1800, check=True)
    if "Normal termination of Gaussian" not in log.read_text(errors="replace"):
        return stem, False
    subprocess.run((FORMCHK, f"{stem}.chk", f"{stem}.fchk"), cwd=HERE,
                   stdout=subprocess.DEVNULL, check=True)
    return stem, True


def main() -> None:
    if "oracle" not in socket.gethostname().lower():
        raise RuntimeError("electronic acquisition must run on Oracle")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_one, path) for path in sorted(HERE.glob("*.gjf"))]
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
