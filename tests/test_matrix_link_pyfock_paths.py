from pathlib import Path


def test_pyfock_source_resolution_has_no_user_specific_default() -> None:
    scan_path = (
        Path(__file__).parents[1]
        / "packages"
        / "matrix-link"
        / "src"
        / "matrix_link"
        / "scan.py"
    )
    source = scan_path.read_text(encoding="utf-8")
    assert "Documents/New project/.codex-tmp/PyFock" not in source
    assert 'os.environ.get("PYFOCK_SOURCE", "")' in source
