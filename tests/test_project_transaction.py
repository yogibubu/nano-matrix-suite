from __future__ import annotations

import json

import pytest

from matrix_core.project_transaction import ProjectTransaction


def test_project_transaction_publishes_complete_directory_and_retains_it(tmp_path):
    destination = tmp_path / "new-project"
    with ProjectTransaction(destination, preservation="retain") as transaction:
        (transaction.root / "state").mkdir()
        (transaction.root / "state" / "result.json").write_text("{}\n", encoding="utf-8")
        assert not destination.exists()
        published = transaction.commit()

    assert published == destination
    assert (destination / "state" / "result.json").is_file()
    lifecycle = json.loads(
        (destination / "state" / "project-lifecycle.json").read_text(encoding="utf-8")
    )
    assert lifecycle["status"] == "committed"
    assert lifecycle["preservation"] == {
        "project": "retain",
        "temporary_artifacts": "remove_on_close",
    }


def test_project_transaction_cleans_staging_on_close_after_failure(tmp_path):
    destination = tmp_path / "failed-project"

    with pytest.raises(RuntimeError, match="controlled failure"):
        with ProjectTransaction(destination) as transaction:
            (transaction.root / "partial.txt").write_text("partial", encoding="utf-8")
            raise RuntimeError("controlled failure")

    assert not destination.exists()
    assert not tuple(tmp_path.glob(".failed-project.matrix-staging-*"))


def test_project_transaction_never_adopts_an_existing_even_empty_folder(tmp_path):
    destination = tmp_path / "existing-project"
    destination.mkdir()

    with pytest.raises(FileExistsError):
        with ProjectTransaction(destination):
            pass

    assert destination.is_dir()
