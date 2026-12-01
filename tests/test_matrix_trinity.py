from __future__ import annotations


def test_curvilinear_job_facades_are_explicit_and_distinct() -> None:
    import matrix_trinity
    from matrix_trinity.curvilinear_rovib import CurvilinearDeltaBVibJob as MethodJob
    from matrix_trinity.deltabvib_service import CurvilinearDeltaBVibJob as PersistentJob

    assert len(matrix_trinity.__all__) == len(set(matrix_trinity.__all__))
    assert all(hasattr(matrix_trinity, name) for name in matrix_trinity.__all__)
    assert matrix_trinity.CurvilinearDeltaBVibJob is PersistentJob
    assert matrix_trinity.MethodAwareCurvilinearDeltaBVibJob is MethodJob
    assert MethodJob is not PersistentJob
