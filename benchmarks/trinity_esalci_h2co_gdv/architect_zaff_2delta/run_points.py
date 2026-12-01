"""Run the prepared H2CO single-point gradients serially on Oracle."""

from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
GDV = shutil.which("gdv")
FORMCHK = shutil.which("formchk")
if not GDV or not FORMCHK:
    raise RuntimeError("gdv and formchk are required")

for folder in sorted(ROOT.glob("mode_*")):
    if (folder / "point.fchk").exists():
        print(f"reusing {folder.name}", flush=True)
        continue
    subprocess.run((GDV, "point.gjf"), cwd=folder, check=True, timeout=900,
                   stdout=subprocess.DEVNULL)
    log = (folder / "point.log").read_text(errors="replace")
    if "Normal termination of Gaussian" not in log:
        raise RuntimeError(f"Gaussian failed at {folder}")
    subprocess.run((FORMCHK, "point.chk", "point.fchk"), cwd=folder,
                   check=True, timeout=60, stdout=subprocess.DEVNULL)
    print(f"finished {folder.name}", flush=True)
