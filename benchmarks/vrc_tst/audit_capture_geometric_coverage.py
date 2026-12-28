"""Compare saved fits' coverage in one common physical distance metric."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root, output):
    host = host_identity()
    from matrix_core import atomic_json_write
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_pes import PairDistanceChart
    cases = {}
    for name in ('methanol_reference', 'h2s_oh', 'syn_vinyl_alcohol_cn'):
        if name == 'methanol_reference':
            previous = Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
            field = ScanCompletedPairInteraction.from_dict(json.loads((previous/'pair_residual_scan_monotone/model.json').read_text()))
            if field.potential_id != '4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6':
                raise ValueError('verified original reference identity required')
            data = np.load(previous/'independent_capture/qm_observations.npz')
            x, held = data['xyz_angstrom'],data['held']
            chart = field.parent.chart; permutations = field.parent.residual.symmetry_permutations
        else:
            source = Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans/fit_root_followed/endpoints.npz'
            data = np.load(source); x,held = data['xyz'],data['held']
            field = PairResidualInteraction.from_dict(json.loads((root/name/'selected/selected_parent_field.json').read_text()))
            groups = field.chart.fragment_atoms; na,nb = map(len,groups)
            chart = PairDistanceChart(tuple((a,b) for a in groups[0] for b in groups[1]))
            permutations = []
            for p in field.residual.symmetry_permutations:
                pa,pb = np.array(p[1:1+na])-1,np.array(p[1+na:1+na+nb])-1-na
                permutations.append(tuple(int(a*nb+b) for a in pa for b in pb))
        q = chart.features(x); train = np.setdiff1d(np.arange(len(x)),held)
        distances = np.full((len(x),len(train)),np.inf)
        for p in permutations:
            distances = np.minimum(distances,np.sqrt(np.mean((q[:,None]-q[train][:,p][None])**2,axis=2)))
        distances[train,np.arange(len(train))] = np.inf
        near = distances.min(1)
        cases[name] = dict(training_count=len(train),control_count=len(held),
            metric='RMS over all interfragment nuclear distances, angstrom; minimized over molecular permutations',
            nearest_training_quantiles_10_50_90_100=np.quantile(near[train],[.1,.5,.9,1.]).tolist(),
            nearest_control_quantiles_10_50_90_100=np.quantile(near[held],[.1,.5,.9,1.]).tolist(),
            coefficients_changed=False,new_qm_points=0)
        print(json.dumps(dict(case=name,**cases[name])),flush=True)
    atomic_json_write(output,dict(host=host,cases=cases),allow_nan=False)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.root.resolve(),a.output.resolve())
