"""Repeat the scoped TRINITY/PDVCI/LOCK audit without molecular QC jobs.

Run from any directory: python tools/audit_trinity_lock.py --report /path/audit.json
Requires the repository development environment, including pytest.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('matrix-trinity', 'matrix-vpt2-vci', 'matrix-pdvci', 'matrix-rovib')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--smith-integration', action='store_true',
                        help='also qualify SMITH and the complete KEYMAKER/CLI integration suites')
    options = parser.parse_args()
    destination = options.report.resolve()
    # Executing a script inside tools adds tools/ to sys.path, whose regular
    # benchmarks package would override the repository namespace package.
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT/"tools"]
    sys.path[:0] = [str(ROOT)] + [str(p) for p in (ROOT/'packages').glob('*/src')]
    os.chdir(ROOT)
    os.environ['MATRIX_HOME'] = str(ROOT)
    # Bind the repository benchmark namespace before pytest prepends test paths.
    # Otherwise tools/benchmarks can shadow the scientific fixture namespace.
    importlib.import_module("benchmarks")
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
    import numpy
    import scipy
    import pytest

    sources = []
    inventory = {}
    packages = (*PACKAGES, 'matrix-smith') if options.smith_integration else PACKAGES
    for package in packages:
        files = sorted((ROOT/'packages'/package/'src').rglob('*.py'))
        for path in files:
            ast.parse(path.read_text(), filename=str(path))
        module = importlib.import_module(package.replace('-', '_'))
        for name in module.__all__:
            getattr(module, name)
        inventory[package] = dict(python_modules=len(files),
                                  public_exports=len(module.__all__),
                                  syntax_ok=True, exports_resolve=True)
        sources.extend(files)
    tests = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT/'tests').glob('test_*.py')
                   if any(token in p.name for token in ('trinity', 'pdvci', 'vpt2', 'lock', 'rovib'))
                   or p.name in ('test_keymaker_protocol_library.py', 'test_hybrid_vibrations.py'))
    if options.smith_integration:
        tests = sorted(set(tests).union({
            'tests/test_matrix_smith.py', 'tests/test_keymaker.py', 'tests/test_matrix_cli.py',
            'tests/test_smith_audit_closure.py', 'tests/test_matrix_smith_closed_contact_selection.py',
            'tests/test_matrix_smith_sparse_minimum_runtime.py',
            'tests/test_matrix_noncovalent_minimum_protocol.py',
            'tests/test_matrix_oracle_multicenter_domains.py',
            'tests/test_matrix_oracle_auxiliary_contacts.py',
            'tests/test_matrix_oracle_contact_graph.py',
        }))
    if options.smith_integration:
        sources.extend((ROOT/'packages/matrix-oracle/src/matrix_oracle'/name)
                       for name in ('auxiliary_contacts.py', 'contact_graph.py',
                                    'multicenter_domains.py', 'sonic_contract_builder.py'))
    sources.extend(ROOT/p for p in tests)
    sources.extend((ROOT/'packages/matrix-core/src/matrix_core/data/keymaker_protocols').glob('*.json'))
    sources.extend(ROOT/p for p in (
        'tools/audit_trinity_lock.py',
        'packages/matrix-core/src/matrix_core/protocol_library.py',
        'packages/matrix-gui/src/matrix_gui/isotope_acquisition.py',
        'packages/matrix-rovib/src/matrix_rovib/_lock_native.cpp',
        'benchmarks/pdvci/molecular/malonaldehyde/hybrid_lam_sam.py',
    ))
    fingerprints = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(set(sources))}
    native = importlib.import_module('matrix_rovib._lock_native')
    report = dict(schema='matrix.trinity_lock.audit.v1',
                  platform=platform.platform(), python=sys.version, numpy=numpy.__version__,
                  scipy=scipy.__version__, inventory=inventory, test_modules=tests,
                  native_backend=Path(native.__file__).relative_to(ROOT).as_posix(),
                  source_sha256=fingerprints, molecular_qc_jobs_submitted=0)
    started = time.monotonic()

    class Results:
        def pytest_sessionfinish(self, session, exitstatus):
            terminal = session.config.pluginmanager.get_plugin('terminalreporter')
            report.update(exitstatus=int(exitstatus), elapsed_seconds=time.monotonic()-started,
                          counts={k:len(v) for k,v in terminal.stats.items()
                                  if k in ('passed', 'failed', 'skipped', 'error', 'xfailed')})

    status = pytest.main(['-q', '--tb=short', *tests], plugins=[Results()])
    report['source_unchanged_during_audit'] = all(
        hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == digest
        for p, digest in fingerprints.items())
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    return int(status) if report['source_unchanged_during_audit'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
