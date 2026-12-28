"""Checkpoint and method-selection checks without running force-field optimizations."""
import importlib.util
import json
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_benchmark():
    path = Path(__file__).resolve().parents[1] / 'tools/benchmarks/benchmark_zaff0_transferability.py'
    spec = importlib.util.spec_from_file_location('transfer_benchmark_test', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_competitor_only_does_not_optimize_zaff(monkeypatch, tmp_path):
    m = load_benchmark()
    geometry = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    path = tmp_path / 'water.xyz'
    m.write_xyz(path, ('O', 'H', 'H'), geometry)
    monkeypatch.setattr(m, 'zaff0_optimize', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('ZAFF rerun')))
    import matrix_chem
    monkeypatch.setattr(matrix_chem, 'build_topology_objects', lambda *a: (None, SimpleNamespace(bonds=((0, 1), (0, 2))), None, None, None))
    monkeypatch.setattr(m, 'mmff_optimize', lambda *a: (geometry, True, 'mock', 0.))
    rows = m.one_system(path, Path('xtb'), None, 1, ('MMFF',))
    assert [r.method for r in rows] == ['MMFF']
    assert rows[0].success
    assert rows[0].bond_mae_angstrom == 0.


def test_resume_requests_only_missing_methods(monkeypatch, tmp_path):
    m = load_benchmark()
    geometry = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    m.write_xyz(tmp_path / 'water.xyz', ('O', 'H', 'H'), geometry)
    original = m.Result('water', 'ZAFF0', 3, True, 0., 0., 0., 0., 0., True, 12., 'archived')
    output = tmp_path / 'results.json'
    output.write_text(json.dumps({'results': [m.asdict(original)]}))
    calls = []
    def worker(path, xtb, amber, threads, methods):
        calls.append(methods)
        return [m.Result('water', 'MMFF', 3, True, 0., 0., 0., 0., 0., True, 0., 'mock')]
    monkeypatch.setattr(m, 'one_system', worker)
    class InlinePool:
        def __init__(self, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def submit(self, fn, *args):
            f = Future()
            f.set_result(fn(*args))
            return f
    monkeypatch.setattr(m, 'ProcessPoolExecutor', InlinePool)
    argv = ['benchmark', '--geometry-root', str(tmp_path), '--output', str(output), '--xtb', 'xtb', '--methods', 'ZAFF0', 'MMFF', '--all-systems', '--resume']
    monkeypatch.setattr(sys, 'argv', argv)
    m.main()
    assert calls == [('MMFF',)]
    rows = json.loads(output.read_text())['results']
    assert len(rows) == 2
    assert next(r for r in rows if r['method'] == 'ZAFF0') == m.asdict(original)
    calls.clear()
    m.main()
    assert calls == []


def test_holdout_summary_uses_identical_membership_and_exposes_failures():
    path = Path(__file__).resolve().parents[1] / 'tools/benchmarks/summarize_transferability_holdouts.py'
    spec = importlib.util.spec_from_file_location('holdout_summary_test', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rows=[]
    for system in ('a','b','c'):
        for method in m.METHODS:
            row=dict(system=system,method=method,success=True,topology_preserved=True,
                     bond_mae_angstrom=.01,angle_mae_degrees=1.,cartesian_rmsd_angstrom=.02,
                     dihedral_mae_degrees=0.,dihedral_count=1)
            if (system,method)==('b','MMFF'):
                row['bond_mae_angstrom']=None;row['success']=False
            if (system,method)==('c','GAFF2'):row['success']=False
            rows.append(row)
    result=m.summarize(dict(complete=True,systems=['a','b','c'],results=rows))
    assert result['common_evaluable_systems']==['a','c']
    assert result['common_converged_systems']==['a']
    assert len(result['incomplete_or_nonconverged'])==2
    assert {d['n'] for d in result['common_evaluable'].values()}=={2}
    assert result['full_set']['MMFF']['attempted']==3
    assert result['full_set']['MMFF']['n']==2
    import pytest
    with pytest.raises(ValueError,match='incomplete'):
        m.summarize(dict(complete=False))
    with pytest.raises(ValueError,match='Duplicate result'):
        m.summarize(dict(complete=True,systems=['a','b','c'],results=rows+[rows[0]]))
