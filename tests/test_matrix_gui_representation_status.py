import json


def test_gui_queue_reconciles_representation_basin_and_fallback_status(tmp_path):
    from matrix_gui.simulation_queue import SimulationQueue

    request = tmp_path / "request.json"
    request.write_text("{}")
    queue = SimulationQueue(tmp_path / "queue.json")
    entry = queue.enqueue(request, sampler="MIFUNE", execution_target={"host": "ORACLE"})
    status = tmp_path / "simulation-job.json"
    status.write_text(json.dumps({
        "status": "running",
        "representation_mode": "PERIODIC_EMBEDDING",
        "basin_id": "A",
        "fallback_used": True,
        "fallback_reason": "unsupported backend",
    }))
    queue.update(entry["id"], status="running")
    queue.reconcile()
    current = queue.entries()[0]
    assert current["id"] == entry["id"]
    assert current["representation_mode"] == "PERIODIC_EMBEDDING"
    assert current["basin_id"] == "A"
    assert current["fallback_used"]
