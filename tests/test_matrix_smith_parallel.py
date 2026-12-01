from matrix_smith.parallel import MAX_LOCAL_WORKERS, resolve_local_workers


def test_local_worker_policy_caps_and_bounds_workers(monkeypatch):
    assert resolve_local_workers(99, 2) == 2
    assert resolve_local_workers(99, 99) == MAX_LOCAL_WORKERS
    monkeypatch.setenv("MATRIX_SMITH_MAX_WORKERS", "3")
    assert resolve_local_workers(99, 99) == 3
