from __future__ import annotations

from pathlib import Path

import pytest

from matrix_link import LCB26CacheError, lcb26_geometry_paths, resolve_lcb26_geometry


def test_lcb26_resolver_rejects_missing_cache(tmp_path: Path) -> None:
    with pytest.raises(LCB26CacheError, match="missing"):
        resolve_lcb26_geometry(tmp_path, "glycine.xyz")


def test_lcb26_resolver_accepts_xtb_geometries(tmp_path: Path) -> None:
    geometry = tmp_path / "geometries" / "XTB" / "glycine.xyz"
    geometry.parent.mkdir(parents=True)
    geometry.write_text("1\n\nH 0 0 0\n")
    assert lcb26_geometry_paths(tmp_path, dataset="XTB") == (geometry.resolve(),)
    assert resolve_lcb26_geometry(tmp_path, "glycine", dataset="XTB") == geometry.resolve()
