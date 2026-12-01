from __future__ import annotations
import pytest
from matrix_smith import validate_xyzin, smith_workflow_plan
from matrix_smith.checkpoint import read_smith_checkpoint, write_smith_checkpoint

def test_smith_maintenance_boundaries(tmp_path):
    assert not validate_xyzin(tmp_path / "missing.xyzin")["valid"]
    checkpoint=tmp_path / "state.json"; write_smith_checkpoint({"completed":["gic"]}, checkpoint)
    assert read_smith_checkpoint(checkpoint)["completed"] == ["gic"]
    with pytest.raises(ValueError): smith_workflow_plan("invalid")
