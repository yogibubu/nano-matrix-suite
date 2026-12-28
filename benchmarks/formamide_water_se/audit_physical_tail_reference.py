"""Compare a frozen-bath angular potential with existing relaxed water data.

The relaxed energies are a separate path. They are never inserted as frozen
bath observations and their transverse ZPE is never added to this Hamiltonian.
"""
from pathlib import Path
import json, os, sys
import numpy as np
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote scientific audit only')
    out = ROOT/'global_angular_chart'; raw = json.loads((out/'existing_relaxed_water_reference.json').read_text())
    z = np.load(ROOT/'analytic_4D/native_source.npz'); cm = 219474.6313632
    origin_offset = (raw['points'][0]['energy_hartree']-z['energy_hartree'][0])*cm
    q = np.zeros((len(raw['points']), 4)); q[:, 3] = np.deg2rad([p['q_deg'] for p in raw['points']])
    relaxed = (np.array([p['energy_hartree'] for p in raw['points']])-z['energy_hartree'][0])*cm
    points = np.zeros((721, 4)); points[:, 3] = np.linspace(-np.pi, np.pi, len(points))
    rows = []
    for case in (8, 9, 10):
        model = DampedPeriodicHermiteSurface.from_dict(json.loads((out/f'damped_periodic_case{case}.json').read_text()))
        frozen = model.evaluate(q, allow_extrapolation=True); curve = model.evaluate(points, allow_extrapolation=True)
        slope = model.evaluate(points, (0,0,0,1), allow_extrapolation=True)
        minima = np.flatnonzero((slope[:-1] < 0) & (slope[1:] >= 0))
        outside = abs(points[:, 3]) >= np.pi/2
        rows.append(dict(case=case, frozen_source_energies_cm=frozen.tolist(),
            frozen_minus_old_relaxed_cm=(frozen-relaxed).tolist(),
            compatible_with_old_relaxed_energy_lower_envelope=bool(np.min(frozen-relaxed) >= -2.),
            water_180_energy_cm=float(curve[-1]),
            minimum_for_abs_water_ge_90_cm=float(curve[outside].min()),
            water_axis_minima_degrees=np.degrees(points[minima,3]).tolist(),
            water_axis_minimum_cm=float(curve.min())))
    report = dict(schema='matrix.benchmark.physical_tail_reference.v1', source=raw,
        old_planar_energy_minus_current_parent_cm=float(origin_offset), relaxed_source_energies_cm=relaxed.tolist(),
        cases=rows, new_QM=0, old_ZPE_added=False, relaxed_points_used_as_frozen_observations=False,
        interpretation='Necessary consistency check within the old water path only; no validation of coupled hydrogen tails',
        final_DeltaVib_ready=False)
    (out/'physical_tail_reference_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'source'}), flush=True)


if __name__ == '__main__': main()
