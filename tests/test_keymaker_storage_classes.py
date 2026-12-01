from pathlib import Path

from matrix_gui.keymaker_session_control import StorageManager


def test_storage_separates_validated_cache_tests_and_temporaries(tmp_path: Path):
    (tmp_path / "libraries" / "validated").mkdir(parents=True)
    (tmp_path / "cache").mkdir()
    (tmp_path / "tests" / "preliminary").mkdir(parents=True)
    (tmp_path / "state").mkdir()
    (tmp_path / "libraries" / "validated" / "glycine.json").write_text("{}")
    (tmp_path / "cache" / "x.json").write_text("{}")
    (tmp_path / "tests" / "preliminary" / "failed.out").write_text("x")
    (tmp_path / "state" / "run.log").write_text("x")
    report = StorageManager(tmp_path).report()
    classes = {Path(row["path"]).name: row["data_class"] for row in report["largest"]}
    assert classes["glycine.json"] == "validated-scientific"
    assert classes["x.json"] == "cache"
    assert classes["failed.out"] == "test-artifact"
    assert classes["run.log"] == "temporary"
