import hashlib
import json
from types import SimpleNamespace

import pytest

from matrix_gui.owner_engines.geometry_optimization import GeometryOptimizationWorkflow


@pytest.mark.parametrize('changed', [False, True])
@pytest.mark.parametrize('failed', [False, True])
def test_resume_reuses_exact_input_without_perception(tmp_path, changed, failed, monkeypatch):
    import matrix_gui.owner_engines.geometry_optimization as module
    calls = []
    monkeypatch.setattr(module, 'workflow_step', lambda *args: SimpleNamespace(status='failed' if failed else 'pending'))
    monkeypatch.setattr(module, 'restart_workflow_step', lambda *args: calls.append('restart'))
    monkeypatch.setattr(module, 'write_workflow_plan', lambda *args: calls.append('persist'))
    source = tmp_path/'input.xyzin'
    source.write_text('frozen chart')
    run = tmp_path/'run'
    run.mkdir()
    (run/'optimizer_checkpoint.json').write_text('{}')
    (run/'optimizer_cache_contract.json').write_text(json.dumps({
        'input_path': str(source), 'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}))
    if changed:
        source.write_text('different chart')
    updates = {}
    fake = SimpleNamespace(active=False, plan=None, project=SimpleNamespace(workspace=tmp_path),
        state=SimpleNamespace(prepared_xyzin=str(source), link_run_directory=str(run)),
        _required_path=lambda path, label: __import__('pathlib').Path(path),
        _set_state=lambda **kw: updates.update(kw))
    if changed:
        with pytest.raises(RuntimeError, match='input differs'):
            GeometryOptimizationWorkflow.prepare_resume(fake)
        assert not updates
        assert not calls
    else:
        GeometryOptimizationWorkflow.prepare_resume(fake)
        assert updates['phase'] == 'awaiting_link_confirmation'
        assert source.read_text() == 'frozen chart'
        assert calls == (['restart', 'persist'] if failed else [])
