"""Repository tests consistently resolve integrated packages from this checkout."""

from importlib.util import find_spec
from pathlib import Path

import pytest


@pytest.mark.parametrize("package", ["trinity", "gf", "gfn2", "cli", "rovib"])
def test_integrated_package_resolves_from_current_checkout(package):
    root = Path(__file__).resolve().parents[1]
    expected = root / "packages" / f"matrix-{package}" / "src" / f"matrix_{package}"
    spec = find_spec(f"matrix_{package}")
    assert spec is not None
    assert Path(spec.origin).resolve().parent == expected
