"""Freeze a finite periodic functional delta before evaluating held-out E/G."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import numpy as np
from matrix_architect.fourier_force_fit import fit_fourier_energy_gradient


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('specification',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--expected-host',required=True)
    a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    spec=json.loads(a.specification.read_text());a.output.mkdir(parents=True,exist_ok=True)
    loader=importlib.util.spec_from_file_location('torsion_observations',spec['observation_module'])
    module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module)
    plan=json.loads(Path(spec['rotor_plan']).read_text());report=dict(host=socket.getfqdn(),new_electronic_jobs=0,
        specification_sha256=hashlib.sha256(a.specification.read_bytes()).hexdigest(),cases={})
    for name,case in spec['cases'].items():
        old=json.loads(Path(case['baseline_observations_file']).read_text())
        for key in case['baseline_observations_keys']:old=old[key]
        next(o for o in old if all(v==0 for v in o['phases']))
        def observation(point):
            baseline=next(o for o in old if Path(o['path']).stem==point['baseline_stem'])
            target=module.torsion_observation(Path(point['fchk']),baseline['phases'],point['role'],plan)
            return dict(phases=baseline['phases'],energy=target['energy']-baseline['energy'],
                gradient=(np.asarray(target['gradient'])-baseline['gradient']).tolist(),
                baseline_sha256=baseline['sha256'],target_sha256=target['sha256'])
        fit=[observation(point) for point in case['points'] if point['role']=='fit']
        anchor=next(o for o in fit if all(v==0 for v in o['phases']))
        surface,audit=fit_fourier_energy_gradient([o['phases'] for o in fit],
            [o['energy']-anchor['energy'] for o in fit],[o['gradient'] for o in fit],
            spec['wavevectors'],derivative_weight_radian=spec['derivative_weight_radian'])
        frozen=dict(surface=surface.to_dict(),absolute_reference_delta_hartree=anchor['energy'],
            fit_observations=fit,fit_audit=audit)
        target=a.output/(name+'-frozen.json');serialized=json.dumps(frozen,indent=2)+'\n'
        if target.exists() and target.read_text()!=serialized:raise ValueError('Preserve frozen model identity')
        target.write_text(serialized)
        # Only now open the independent validation fields.
        controls=[observation(point) for point in case['points'] if point['role']=='validation']
        errors={}
        for purpose,points in [('fit',fit),('validation',controls)]:
            if not points:raise ValueError('Both fit and independent control observations required')
            energy=[];gradient=[]
            for o in points:
                e,g,_=surface.derivatives(o['phases'])
                energy.append((e-o['energy']+anchor['energy'])*219474.6313705)
                gradient.extend((g-o['gradient'])*219474.6313705)
            errors[purpose]=dict(maximum_energy_error_cm=float(np.max(abs(np.asarray(energy)))),
                maximum_gradient_error_cm_per_rad=float(np.max(abs(np.asarray(gradient)))))
        report['cases'][name]=dict(frozen_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            frozen=frozen,controls=controls,errors=errors,
            qualified=all(v['maximum_energy_error_cm']<=spec['energy_gate_cm'] and
                v['maximum_gradient_error_cm_per_rad']<=spec['gradient_gate_cm_per_rad'] for v in errors.values()))
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
