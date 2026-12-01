from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[1]


def test_dme_g36_observed_archive_is_complete_and_schema_valid():
    directory = ROOT / "examples/lock/dme_g36_2009"
    report = json.loads((directory / "import_report.json").read_text(encoding="utf-8"))
    schema = json.loads(
        (ROOT / "docs/schemas/matrix.lock.dme_g36_observations.v1.json").read_text(
            encoding="utf-8"
        )
    )
    Draft202012Validator(schema).validate(report)
    with gzip.open(directory / "observations.csv.gz", "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == report["component_count"] == 6830
    assert {row["torsional_species"] for row in rows} == {"AA", "AE", "EA", "EE"}
    assert {row["role"] for row in rows} == {"training", "validation", "test"}
    assert max(max(int(row["upper_J"]), int(row["lower_J"])) for row in rows) == 70
