"""Stage private GDV sources/libraries without changing the installed tree."""

from pathlib import Path
import hashlib
import json
import shutil
import socket

src = Path("/home/enzo/gaussian_versions/gdv.j32/gdv")
root = Path("/local/scratch/home/enzo/gdv-mcpdft-20261225")
if socket.gethostname() != "oracle.sns.it":
    raise RuntimeError("This build definition is qualified only for Oracle.")
build = root / "build"
build.mkdir(mode=0o750, exist_ok=True)
build.chmod(0o750)
record = root / "native_source_sha256.json"
manifest = json.loads(record.read_text()) if record.exists() else {}
links = ("l510", "l608", "l1003")
mutable = {link + suffix for link in links for suffix in (".F", ".a")}
executables = {link + ".exe" for link in links}
for name in sorted(mutable | executables):
    digest = hashlib.sha256((src / name).read_bytes()).hexdigest()
    if name in manifest and manifest[name] != digest:
        raise RuntimeError(f"Installed native GDV file changed: {name}")
    manifest[name] = digest
for item in src.iterdir():
    target = build / item.name
    if item.name in executables and target.is_symlink():
        if target.resolve() != item.resolve():
            raise RuntimeError(f"Preserve a separately modified executable: {target}")
        target.unlink()
        continue
    if item.name in mutable and target.is_symlink():
        if target.resolve() != item.resolve():
            raise RuntimeError(f"Preserve a separately modified dependency: {target}")
        target.unlink()
        shutil.copy2(item, target)
        continue
    if target.exists() or target.is_symlink():
        continue
    if item.name in mutable:
        shutil.copy2(item, target)
    elif item.name not in executables:
        target.symlink_to(item)
(root / "native_source_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(build)
