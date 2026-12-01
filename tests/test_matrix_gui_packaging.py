from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_gui_compute_install_does_not_force_desktop_engines() -> None:
    metadata = tomllib.loads(
        (ROOT / "packages/matrix-gui/pyproject.toml").read_text(encoding="utf-8")
    )["project"]

    dependencies = tuple(metadata["dependencies"])
    assert not any(
        requirement.startswith(("aimnet", "openmm", "openmmml", "pyfock"))
        for requirement in dependencies
    )
    assert "reportlab>=4.0" in dependencies

    extras = metadata["optional-dependencies"]
    assert "aimnet>=0.2" in extras["ml"]
    assert "pyfock==0.1.7" in extras["ml"]
    assert all("python_version >= '3.12'" in item for item in extras["openmm"])
    assert set(extras["openmm"]).issubset(extras["desktop"])
