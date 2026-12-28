#!/usr/bin/env python3
"""Reproduce the HW/H31 audit on Oracle or MAC-STUDIO; never on a laptop."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import runpy
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    host = socket.gethostname()
    model = ''
    if platform.system() == 'Darwin':
        model = subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip()
    if host.split('.')[0] != 'oracle' and model != 'Mac15,14':
        raise SystemExit('Numerical verification is restricted to verified Oracle or MAC-STUDIO')
    sys.path[:0] = [str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
    tests = ['tests/test_watson_hw_references.py', 'tests/test_normal_hw_h31.py',
             'tests/test_fundamental_herman_wallis.py', 'tests/test_matrix_lock_contracted_rovib.py',
             'tests/test_trinity_lock_audit.py']
    checked = subprocess.run([sys.executable, '-m', 'pytest', '-q', *tests], cwd=ROOT,
                             text=True, capture_output=True)
    print(checked.stdout, end='')
    if checked.stderr:
        print(checked.stderr, file=sys.stderr, end='')
    if checked.returncode:
        raise SystemExit(checked.returncode)
    refs = runpy.run_path(str(ROOT/tests[0]))
    result = dict(schema='matrix.trinity.lock.normal_hw_h31.validation.v1',
        host=host, hardware_model=model or None, python=platform.python_version(),
        test_command=[sys.executable, '-m', 'pytest', '-q', *tests],
        test_output=checked.stdout.strip(),
        watson_1987=dict(a1_coriolis=refs['watson_1987_a1'](),
            a2_electrical=refs['watson_1987_a2_electrical'](),
            a2_mechanical=refs['watson_1987_a2_coriolis'](),
            scope='Eqs22,69,70; controlled mechanical inputs, not the published CO2 force field'),
        watson_1988=dict(parallel={name: refs['watson_1988_parallel'](name) for name in ('CO2', 'N2O')},
            perpendicular_CO2=refs['watson_1988_perpendicular'](),
            scope='published rounded CO2/N2O parameters; independent resonant matrix diagonalization; perpendicular A2 is the high-J limit'),
        watson_1992=dict(parallel=refs['watson_1992_parallel'](),
            scope='Eqs11,30,34,36,38,39 with controlled theta tensors; not a reproduction of H3+ TableI'),
        implementation_scope='nonresonant fundamental Taylor amplitudes through second order; leading harmonic-denominator H31 with retained resonances; caller-qualified coordinate jets')
    files = [ROOT/p for p in tests]+[Path(__file__).resolve()]
    files += [ROOT/'packages/matrix-trinity/src/matrix_trinity'/name for name in
              ('normal_rovib.py', 'normal_hw.py', 'herman_wallis.py', '__init__.py')]
    files += [ROOT/'packages/matrix-rovib/src/matrix_rovib'/name for name in ('herman_wallis.py', '__init__.py')]
    files += sorted((ROOT/'docs/science/references/herman_wallis').glob('*.pdf'))
    result['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(f'Validation evidence: {args.output}')


if __name__ == '__main__':
    main()
