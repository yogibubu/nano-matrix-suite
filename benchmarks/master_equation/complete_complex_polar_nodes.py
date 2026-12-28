"""Acquire exactly four approved polar fit nodes, preserving both checking roles."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main():
    host = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if host != 'Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root = Path(__file__).resolve().parents[2]
    job = root / 'molecular'
    sys.path.insert(0, str(job / 'runtime'))
    import numpy as np
    from scipy.spatial.transform import Rotation
    from qualify_oh_ch3oh_stationary import Surface, MASS

    base = job / 'output/master_equation'
    folder = base / 'polar_completion'
    plan = json.loads((folder / 'plan.json').read_text())
    approval = json.loads((folder / 'approval.json').read_text())
    if not approval['approved'] or approval['plan_sha256'] != digest(folder / 'plan.json'):
        raise ValueError('approval bound to frozen completion plan required')
    if plan['new_fit_angles_degree'] != [195., 225., 270., 330.] or plan['checking_angles_degree'] != [210., 240.]:
        raise ValueError('approved four-node plan or checking roles changed')
    old = base / 'polar_two_node_refinement'
    if digest(old / 'samples.json') != plan['previous_samples_sha256']:
        raise ValueError('original observations changed')
    for path, key in ((job / 'input/RC_hessian.npz', 'reference_geometry_sha256'),
                      (job / 'input/RC.json', 'reference_energy_sha256'),
                      (job / 'runtime/energy.dylib', 'library_sha256'),
                      (job / 'runtime/CH5O2_VBMM_2023.checked.f', 'scalar_source_sha256')):
        if digest(path) != plan[key]:
            raise ValueError('source/reference identity changed')
    identity = dict(plan_sha256=digest(folder / 'plan.json'), driver_sha256=digest(__file__))
    identity_path = folder / 'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('acquisition identity changed; checkpoint preserved')
    save(identity_path, identity)
    row = json.loads((old / 'samples.json').read_text())['profiles'][0]
    orbit = next(p for p in json.loads((base / 'soft_motion_plan.json').read_text())['profiles']
                 if p['name'] == 'fragment_COM_polar')
    x = np.load(job / 'input/RC_hessian.npz')['xyz_A']
    center = np.average(x[6:], axis=0, weights=MASS[6:])
    delta = center - np.array(orbit['pivot_A'])
    axis = np.array(orbit['axis'])
    reference = json.loads((job / 'input/RC.json').read_text())['energy_hartree']
    observations = dict(zip(row['coordinates'], row['energies_cm']))
    cache = folder / 'scalar_packets'
    cache.mkdir(exist_ok=True)
    pes = Surface(job / 'runtime/energy.dylib')
    for angle in plan['new_fit_angles_degree']:
        y = x.copy()
        y[6:] += Rotation.from_rotvec(axis * np.deg2rad(angle)).apply(delta) - delta
        path = cache / (hashlib.sha256(y.tobytes()).hexdigest() + '.json')
        if path.exists():
            packet = json.loads(path.read_text())
            if packet['angle_degree'] != angle or packet['xyz_A'] != y.tolist():
                raise ValueError('cached geometry identity mismatch')
            energy = packet['energy_hartree']
        else:
            if len(list(cache.glob('*.json'))) >= 4:
                raise ValueError('approved four-node budget exhausted')
            energy = pes(y)
            save(path, dict(angle_degree=angle, xyz_A=y.tolist(), energy_hartree=energy))
        observations[angle] = (energy - reference) * 219474.6313705
        print('polar fit node', angle, observations[angle], 'cm-1', flush=True)
    angles = sorted(observations)
    result = dict(row, coordinates=angles, energies_cm=[observations[a] for a in angles],
                  validation_indices=[angles.index(a) for a in plan['checking_angles_degree']])
    save(folder / 'samples.json', dict(host=host, plan_sha256=digest(folder / 'plan.json'),
        profiles=[result], new_source_evaluations_this_run=pes.calls,
        acquired_new_geometries=len(list(cache.glob('*.json'))), maximum_new_geometries=4,
        previous_samples_sha256=plan['previous_samples_sha256'], new_electronic_jobs=0,
        new_Hessians=0, new_derivative_stencil_nodes=0))


if __name__ == '__main__':
    main()
