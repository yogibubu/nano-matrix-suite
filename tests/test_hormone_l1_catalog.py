from pathlib import Path
import sys

sys.path[:0] = ["packages/matrix-oracle/src"]
from matrix_oracle.lcb26 import query_lcb26_l1_geometry


def test_hormone_l1_catalog_is_complete_and_explicit() -> None:
    rows = query_lcb26_l1_geometry(Path("data/lcb26"), identifier="hormone_")
    assert len(rows) == 24
    assert {row["catalog_family"] for row in rows} == {"hormones"}
    assert {row["electronic_level"] for row in rows} == {"PL1"}
    assert {row["source_label"] for row in rows} == {"PCSB"}
    assert all(row["depiction_file"].endswith(".svg") for row in rows)
    assert {row["cm5_mayer_status"] for row in rows} == {"COMPLETE"}
    root = Path("data/lcb26/l1_geometries")
    assert all((root / row["depiction_file"]).is_file() for row in rows)
