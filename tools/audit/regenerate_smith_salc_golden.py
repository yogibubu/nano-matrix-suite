#!/usr/bin/env python3
"""Regenerate the versioned SMITH SALC golden corpus intentionally."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_fragments import write_interaction_center_section
from matrix_smith import salc_snapshot_document, write_gicforge_build_sections


def regenerate(
    root: Path,
    registry: Path,
    *,
    case_ids: frozenset[str] = frozenset(),
) -> dict[str, object]:
    previous = json.loads(registry.read_text(encoding="utf-8"))
    decimals = int(previous["rounding_decimals"])
    selected_per_family = int(previous["selected_per_family"])
    definitions = []
    with TemporaryDirectory(prefix="matrix-smith-salc-golden-") as directory:
        temporary = Path(directory)
        for old in previous["entries"]:
            case_id = str(old["id"])
            if case_ids and case_id not in case_ids:
                definitions.append(old)
                continue
            source_text = str(old["source"])
            source = root / source_text
            xyzin = temporary / f"{case_id}.xyzin"
            preprocess_to_enriched_xyz(source, xyzin)
            write_validation_section(xyzin)
            if case_id.startswith("ferrocene"):
                write_interaction_center_section(xyzin)
            definition = write_gicforge_build_sections(
                xyzin,
                symmetrize=True,
                ring_puckering_model="local_out_of_plane",
            )
            definitions.append((case_id, source_text, definition))
    if case_ids:
        generated = {
            str(entry[0]): entry
            for entry in definitions
            if isinstance(entry, tuple)
        }
        entries = []
        for old in previous["entries"]:
            case_id = str(old["id"])
            if case_id not in generated:
                entries.append(old)
                continue
            _case_id, source_text, definition = generated[case_id]
            entries.append(
                salc_snapshot_document(
                    ((case_id, source_text, definition),),
                    rounding_decimals=decimals,
                    selected_per_family=selected_per_family,
                )["entries"][0]
            )
        return {**previous, "entries": entries}
    return salc_snapshot_document(
        tuple(definitions),
        rounding_decimals=decimals,
        selected_per_family=selected_per_family,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="regenerate only the named case (repeatable)",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    registry = root / "tests/fixtures/golden_corpus/smith_gic_salc_coefficients.json"
    payload = regenerate(root, registry, case_ids=frozenset(args.case))
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.write:
        registry.write_text(text, encoding="utf-8")
        print(registry)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
