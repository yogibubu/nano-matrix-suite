"""Remote physical coverage audit; no electronic or DVR calculation."""
from pathlib import Path
import json, os, sys
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime / 'packages').glob('*/src'):
    sys.path.insert(0, str(p))
for p in (ROOT / 'runtime_native_curvature').glob('*'):
    if p.is_dir():
        sys.path.insert(0, str(p))
from matrix_smith import read_gic_definition_from_xyzin, build_eckart_constrained_gic_chart
from matrix_chem.primitive_coordinates import dihedral


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Remote physical domain audit only')
    source = ROOT / 'analytic_4D'
    cfg = np.load(ROOT / 'chart.npz')
    ref, mass = cfg['reference_A'], cfg['masses_amu']
    S = cfg['sonic_displacement_per_q'] @ np.load(source / 'bath_source_polynomial.npz')['coordinate_rechart']
    definition = read_gic_definition_from_xyzin(ROOT / 'smith.xyzin')
    chart = build_eckart_constrained_gic_chart(definition, ref, mass, tolerance=1e-12, max_iterations=120)
    atoms = np.load(source / 'native_source.npz')['theta_atom_indices']
    theta0 = np.array([dihedral(*[int(i)-1 for i in a], ref) for a in atoms])
    rows = []
    directions = list(np.eye(4)) + [np.array([1., 1., 1., 0.]), np.array([1., -1., 1., 0.])]
    for idir, direction in enumerate(directions):
        for amplitude in (.5, 1., 1.5, 2., 2.5, 3., 4., 5., 6.):
            for sign in (-1, 1):
                q = direction * amplitude * sign
                row = dict(direction=idir, q=q.tolist())
                try:
                    x = chart.geometry_at_displacement_angstrom(S @ np.r_[q, np.zeros(17)])
                    theta = np.array([dihedral(*[int(i)-1 for i in a], x) for a in atoms]) - theta0
                    theta = np.arctan2(np.sin(theta), np.cos(theta))
                    normal = np.cross(x[1]-x[0], x[2]-x[0])
                    normal /= np.linalg.norm(normal)
                    row.update(realizable=True, physical_dihedral_degrees=np.degrees(theta).tolist(),
                               H_signed_heights_A=((x[[4, 5, 3]]-x[0]) @ normal).tolist(),
                               XH_distances_A=[float(np.linalg.norm(x[h]-x[a])) for a, h in ((2, 4), (2, 5), (0, 3))])
                except (ValueError, np.linalg.LinAlgError) as error:
                    row.update(realizable=False, reason=str(error))
                rows.append(row)
    report = dict(schema='matrix.benchmark.physical_domain_audit.v1', new_QM=0,
                  purpose='Distinguish physical angular coverage and native-chart limitations from the finite electronic training envelope',
                  directions=[x.tolist() for x in directions], rows=rows,
                  source_error_does_not_qualify_extrapolation=True,
                  final_DeltaVib_ready=False)
    target = source / 'physical_domain_audit.json'
    target.write_text(json.dumps(report, indent=2)+'\n')
    for idir in range(len(directions)):
        ok = [r for r in rows if r['direction'] == idir and r['realizable']]
        bad = [r for r in rows if r['direction'] == idir and not r['realizable']]
        largest = max(ok, key=lambda r: max(abs(v) for v in r['q'])) if ok else None
        print(json.dumps(dict(direction=idir, successful=len(ok), failed=len(bad), largest=largest)), flush=True)


if __name__ == '__main__':
    main()
