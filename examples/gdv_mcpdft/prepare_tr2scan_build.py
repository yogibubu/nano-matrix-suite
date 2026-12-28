"""Stage an independent Oracle build extending the qualified PBE bridge."""
from pathlib import Path
import hashlib
import json
import shutil
import socket

assert socket.gethostname() == "oracle.sns.it", "Oracle build required"
native = Path("/home/enzo/gaussian_versions/gdv.j32/gdv")
base = Path("/local/scratch/home/enzo/gdv-mcpdft-20261225")
root = Path("/local/scratch/home/enzo/gdv-tr2scan-20261225")
build = root / "build"
build.mkdir(mode=0o750, parents=True, exist_ok=True)
build.chmod(0o750)
hashes = {}
for name in ("l510.exe", "l608.a"):
    p = base / "build" / name
    hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
for p in native.iterdir():
    target = build / p.name
    if target.exists() or target.is_symlink():
        continue
    if p.name == "l608.exe":
        continue
    if p.name == "l608.a":
        shutil.copy2(base / "build" / p.name, target)
    elif p.name == "l608.F":
        shutil.copy2(p, target)
    elif p.name == "l510.exe":
        target.symlink_to(base / "build" / p.name)
    else:
        target.symlink_to(p)
# Compilation directories must be real and local: shell cd .. must never
# traverse a symlink into the qualified reference build.
changed = build / "changed-l608"
assert not changed.is_symlink(), "Private compilation directory is a symlink"
changed.mkdir(exist_ok=True)
script = (root / "build_changed.csh").read_text()
script = script.replace(str(base / "build"), str(build))
(root / "build_changed.csh").write_text(script)
(root / "reference_build_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
print(build)
