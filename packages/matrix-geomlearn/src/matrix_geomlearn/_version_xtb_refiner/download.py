"""Download and safely extract the two LCB25 geometry archives."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


BASE_URL = "https://www.skies-village.it/WebTools/Databases/LCB25"
ARCHIVES = ("HPCS2.zip", "PCS2.zip")


def safe_extract(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe zip entry: {member.filename}")
        zf.extractall(destination)


def download(raw_dir: Path, force: bool = False) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        target = raw_dir / name
        if force or not target.exists():
            with urllib.request.urlopen(f"{BASE_URL}/{name}") as response, target.open("wb") as out:
                shutil.copyfileobj(response, out)
        safe_extract(target, raw_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download(args.raw_dir, args.force)


if __name__ == "__main__":
    main()

