"""Read-only acquired-node audit of the analytic parent scan restriction."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root, output):
    host = host_identity()
    from matrix_core import atomic_json_write
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    results = {}
    for name in ('h2s_oh', 'syn_vinyl_alcohol_cn'):
        field = ScanCompletedPairInteraction.from_dict(json.loads((root/name/'validated/final_scan_complete/model.json').read_text()))
        data = np.load(Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans/fit_root_followed/endpoints.npz')
        x,f = data['xyz'],data['frames']
        y = np.column_stack((data['energies'][:,0],data['derivatives'][:,0])); rows = []
        seen = set()
        for patch in field.patches:
            line = patch.training_indices
            if line in seen: continue
            seen.add(line); ids = list(line)
            q,jac = patch.chart.jets(np.ascontiguousarray(x[ids]))
            if np.max(abs(q[:,1:]))>1e-7: continue
            e,g = patch.parent.jets(q)
            restricted = np.column_stack((e,np.einsum('nka,nap,np->nk',f[ids],jac,g)))
            actual = field.parent.predict_jets(x[ids],f[ids])
            completed = field.predict_jets(x[ids],f[ids])
            mismatch = actual-restricted
            rows.append(dict(training_indices=ids, parent_restriction_error=mismatch.tolist(),
                maximum_parent_restriction_energy_error=float(abs(mismatch[:,0]).max()),
                maximum_parent_restriction_gradient_error=float(abs(mismatch[:,1:]).max()),
                completed_error=(completed-y[ids]).tolist(),
                nearest_sampled_parent_radius_distance=[float(min(abs(np.asarray(patch.parent.record['radii'])-r))) for r in q[:,0]]))
        results[name] = rows
        print(json.dumps(dict(case=name, scans=[{k:v for k,v in row.items() if k not in ('parent_restriction_error','completed_error')} for row in rows])),flush=True)
    atomic_json_write(output,dict(host=host,diagnostic_only=True,new_qm_points=0,cases=results),allow_nan=False)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.root.resolve(),a.output.resolve())
