"""Prepare diagnostics in a separate TIRESIA reference overlay."""

import argparse
import json
from pathlib import Path

from _sparks_cli import add_sparks_source

add_sparks_source()

from matrix_sparks.reference.tiresia.overlays.equivalence import prepare_equivalence_export

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    a = p.parse_args()
    result = prepare_equivalence_export(a.source, a.destination)
    (a.destination / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(exported_sources=len(result["changes"]))))
