from pathlib import Path

from matrix_trinity.fragment_delta_correction import prepare_delta_workflow


def test_fragment_delta_workflow_has_a_stable_trinity_owner() -> None:
    assert callable(prepare_delta_workflow)
    assert not (Path(__file__).parents[1] / "packages/matrix-trinity/src/matrix_trinity/survibfit").exists()
