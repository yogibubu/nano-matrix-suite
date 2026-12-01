"""Archive and verify the complete saved formic-acid electronic stencil.

Only electronic input/results enter the archive. Derived sparse mode
contributions and VP2TD comparisons can be regenerated from these points.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MOLECULES = ("monomer", "cyclic_dimer")
REQUIRED_POINT_KEYS = {"xyz", "energy", "gradient", "hessian", "dipole_jacobian"}


def sources() -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    for molecule in MOLECULES:
        folder = ROOT / molecule
        for name in ("reference/reference.gjf", "reference/reference.fchk"):
            source = folder / name
            if not source.is_file():
                raise FileNotFoundError(source)
            members[f"{molecule}/{name}"] = source.read_bytes()
        points = sorted((folder / "point_cache").glob("*.npz"))
        if not points:
            raise ValueError(f"no electronic points for {molecule}")
        for point in points:
            with np.load(point, allow_pickle=False) as data:
                if set(data.files) != REQUIRED_POINT_KEYS:
                    raise ValueError(f"invalid electronic point keys: {point}")
                if not all(np.all(np.isfinite(data[key])) for key in data.files):
                    raise ValueError(f"nonfinite electronic point: {point}")
            members[f"{molecule}/point_cache/{point.name}"] = point.read_bytes()
    return members


def manifest_for(members: dict[str, bytes]) -> dict:
    return {
        "schema": "matrix.trinity.formic-electronic-stencil.v1",
        "method": "B3LYP-D3BJ/6-31G*",
        "backend": "G16.C02",
        "molecules": {
            molecule: {"electronic_points": sum(name.startswith(
                f"{molecule}/point_cache/") for name in members)}
            for molecule in MOLECULES
        },
        "files": {name: {"bytes": len(payload),
                         "sha256": hashlib.sha256(payload).hexdigest()}
                  for name, payload in sorted(members.items())},
    }


def create(archive: Path, manifest_path: Path) -> dict:
    members = sources()
    manifest = manifest_for(members)
    members["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True)
                                + "\n").encode()
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as tar:
                for name, payload in sorted(members.items()):
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    info.mode = 0o644
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = 0
                    tar.addfile(info, io.BytesIO(payload))
    manifest["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify(archive: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema"] != "matrix.trinity.formic-electronic-stencil.v1":
        raise ValueError("unsupported stencil manifest")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("archive checksum mismatch")
    with tarfile.open(archive, mode="r:gz") as tar:
        files = {member.name: tar.extractfile(member).read()
                 for member in tar.getmembers() if member.isfile()}
    expected = manifest["files"]
    if set(files) != set(expected) | {"manifest.json"}:
        raise ValueError("archive member list differs from manifest")
    embedded = json.loads(files.pop("manifest.json"))
    if embedded != {key: value for key, value in manifest.items()
                    if key != "archive_sha256"}:
        raise ValueError("embedded manifest differs from external manifest")
    for name, payload in files.items():
        if len(payload) != expected[name]["bytes"] or (hashlib.sha256(payload).hexdigest()
                != expected[name]["sha256"]):
            raise ValueError(f"archived electronic point changed: {name}")
        if name.endswith(".npz"):
            with np.load(io.BytesIO(payload), allow_pickle=False) as point:
                if set(point.files) != REQUIRED_POINT_KEYS:
                    raise ValueError(f"invalid electronic point: {name}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = (verify(args.archive, args.manifest) if args.verify
              else create(args.archive, args.manifest))
    print(json.dumps({"archive_sha256": result["archive_sha256"],
                      "molecules": result["molecules"]}, indent=2))
