#!/usr/bin/env python3
"""Minify and deterministically gzip the large frozen ZAFF JSON artifacts."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIRECTORIES = (
    ROOT / "benchmarks" / "zaff" / "data",
    ROOT / "benchmarks" / "zaff" / "results",
    ROOT / "benchmarks" / "zaff" / "ring_puckering" / "results",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directories",
        nargs="*",
        type=Path,
        default=list(DEFAULT_DIRECTORIES),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "benchmarks" / "zaff" / "artifact_manifest.json",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    records: list[dict[str, object]] = []
    for directory in args.directories:
        for source in sorted(directory.glob("*.json")):
            if source.resolve() == args.manifest.resolve():
                continue
            payload = json.loads(source.read_text(encoding="utf-8"))
            encoded = (
                json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            source.write_bytes(encoded)
            compressed = source.with_suffix(source.suffix + ".gz")
            with compressed.open("wb") as raw:
                with gzip.GzipFile(
                    filename="",
                    mode="wb",
                    fileobj=raw,
                    compresslevel=9,
                    mtime=0,
                ) as handle:
                    handle.write(encoded)
            records.append(
                {
                    "path": str(source.relative_to(ROOT)),
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                    "bytes": len(encoded),
                    "compressed_path": str(compressed.relative_to(ROOT)),
                    "compressed_sha256": hashlib.sha256(
                        compressed.read_bytes()
                    ).hexdigest(),
                    "compressed_bytes": compressed.stat().st_size,
                }
            )
            print(
                f"{source.relative_to(ROOT)}: {len(encoded)} -> "
                f"{compressed.stat().st_size} bytes"
            )
    manifest = {
        "schema": "matrix.zaff.compressed_artifacts.v1",
        "compression": "gzip-9-deterministic-mtime-0",
        "records": records,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
