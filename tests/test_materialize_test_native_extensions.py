import json
from pathlib import Path
import zipfile

from tools.release.materialize_test_native_extensions import materialize


def test_materialize_extracts_only_manifested_native_extensions(tmp_path: Path) -> None:
    root = tmp_path / "checkout"
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    wheel = wheelhouse / "matrix_chem-1.0-cp313-cp313-macosx.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("matrix_chem/_chem_native.cpython-313-darwin.so", b"native")
        archive.writestr("matrix_chem/unrelated.py", b"ignored")
    manifest = {
        "wheels": [
            {
                "filename": wheel.name,
                "native_extensions": ["matrix_chem/_chem_native.cpython-313-darwin.so"],
            }
        ]
    }
    (wheelhouse / "matrix-wheelhouse-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    written = materialize(wheelhouse, root)

    expected = root / "packages/matrix-chem/src/matrix_chem/_chem_native.cpython-313-darwin.so"
    assert written == (expected,)
    assert expected.read_bytes() == b"native"
    assert not (expected.parent / "unrelated.py").exists()
