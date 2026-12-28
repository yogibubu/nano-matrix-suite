"""Check the unchanged published NH3/Br evaluator against its archived examples."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np


def evaluate(executable, source, points):
    text = '\n'.join(' '.join(f'{v:.16e}' for v in p) for p in points)+'\n'
    output = subprocess.run([str(executable.resolve())], input=text, text=True,
        cwd=source, capture_output=True, check=True).stdout
    parsed = []
    for line in output.splitlines():
        fields = line.split()
        if len(fields) == 16:
            try:
                parsed.append([float(v.replace('D','E')) for v in fields])
            except ValueError:
                pass
    if len(parsed) != len(points):
        raise ValueError('source evaluator did not return one energy/gradient per geometry')
    return np.array(parsed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    points = np.loadtxt(args.source/'example_input.txt')
    base = evaluate(args.executable, args.source, points)
    expected = json.loads((args.source/'si_pes.json').read_text())
    checks = []
    for index, name in enumerate(('CR','TS','CP')):
        differences = []
        for step in (1e-4, 5e-5):
            plus = np.tile(points[index], (15,1)) + np.eye(15)*step
            minus = np.tile(points[index], (15,1)) - np.eye(15)*step
            values = evaluate(args.executable, args.source, np.vstack((plus, minus)))
            numerical = (values[:15,0]-values[15:,0])/(2*step)
            differences.append(dict(step_bohr=step,
                maximum_gradient_error_Eh_bohr=float(np.max(abs(numerical-base[index,1:])))))
        checks.append(dict(point=name, energy_Eh=float(base[index,0]),
            archived_energy_error_Eh=abs(float(base[index,0])-expected[name]['V']),
            maximum_gradient_Eh_bohr=float(np.max(abs(base[index,1:]))),
            finite_differences=differences))
    result = dict(checks=checks, evaluator='unchanged Zenodo nh3br.f + geval.f + CONST',
        atom_order=['H(transferred)','N','H','H','Br'])
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    assert max(r['archived_energy_error_Eh'] for r in checks) < 1e-9
    assert max(r['finite_differences'][-1]['maximum_gradient_error_Eh_bohr'] for r in checks) < 1e-7
    print(json.dumps(result))
