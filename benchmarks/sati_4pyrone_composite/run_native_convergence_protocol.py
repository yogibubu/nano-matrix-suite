#!/usr/bin/env python3
"""Execute fixed all-support potential diagnostics and audit the pilot sweep."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys

import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.native_modal_couplings import sample_connected_mode_hierarchy
from matrix_trinity.vibronic_convergence import (validate_convergence_protocol,
    assess_paired_convergence,aggregate_convergence_status)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-campaign',type=Path,required=True)
    parser.add_argument('--controls-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    a.output.mkdir(parents=True,exist_ok=True)
    config=a.controls_root/'convergence-protocol.json'
    protocol=validate_convergence_protocol(json.loads(config.read_text()))
    protocol_sha=hashlib.sha256(config.read_bytes()).hexdigest()
    def write(name,value):
        path=a.output/name;temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)
    fieldroot=a.source_campaign/'zaff4-final-refinement1'
    manifest=json.loads((fieldroot/'paper-models/manifest.json').read_text())
    rows=[]
    for state,relative in [('S0','final/S0'),('T1','T1-final/T1')]:
        target=a.output/(state+'-hierarchy.npz')
        metadata=a.output/(state+'-hierarchy.json')
        selected=next(row for row in manifest['states'] if row['state']==state)
        if target.exists() and metadata.exists():
            saved=json.loads(metadata.read_text())
            if saved['protocol_sha256']!=protocol_sha or saved['potential_identifier']!=selected['field_sha256']:
                raise ValueError('Previous hierarchy belongs to another field or protocol')
            if hashlib.sha256(target.read_bytes()).hexdigest()!=saved['array_sha256']:
                raise ValueError('Hierarchy arrays changed')
            continue
        path=Path(selected['field']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=selected['field_sha256']:raise ValueError('Frozen field changed')
        field=load_native_pic_field(path);plan=CompiledNativeEnergyPlan(field)
        with np.load(fieldroot/relative/'one-dimensional/frame.npz') as frame:
            reference=frame['reference_angstrom'];dx=frame['displacements_angstrom']
        origin=float(plan.energies(reference[None])[0])
        def potential(q):
            xyz=reference+np.einsum('pm,mac->pac',q,dx)
            return (plan.energies(xyz,workers=4)-origin)*CM_PER_HARTREE
        result=sample_connected_mode_hierarchy(potential,mode_count=len(dx),potential_identifier=digest,
            pair_displacements=protocol['pair_probe_displacements'],triple_amplitudes=protocol['triple_probe_amplitudes'],
            progress=lambda data:write('progress.json',dict(state=state,stage='systematic potential hierarchy',**data)))
        diagnostics=result.pop('diagnostics');np.savez(target,**result)
        diagnostics.update(protocol_sha256=protocol_sha,array_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            pair_count=len(result['pair_modes']),triple_count=len(result['triple_modes']))
        write(state+'-hierarchy.json',diagnostics)
    queue=json.loads((a.controls_root/'mode-convergence-fast/queue-progress.json').read_text())
    for job in queue['jobs']:
        path=a.controls_root/'mode-convergence-fast'/job['name']/'result.json'
        if not path.exists():rows.append(dict(name=job['name'],status='missing'));continue
        result=json.loads(path.read_text());comparison=result['comparisons'][0]
        change=comparison['importance']['difference']
        assessment=assess_paired_convergence(comparison['difference']['rate_s_1'],
            comparison['difference']['sampling_standard_error_s_1'],protocol=protocol,component='basis',
            replicas=len(change['replica_estimates']),independent_validation=False,
            absolute_change_ess=change['absolute_change_effective_sample_size'],
            maximum_change_fraction=change['maximum_absolute_change_fraction'])
        rows.append(dict(name=job['name'],status='pilot_only',assessment=assessment,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            next_basis_control_required=True,omitted_from_final_model=False))
    write('pilot-audit.json',dict(protocol_sha256=protocol_sha,controls=rows,
        global_status=aggregate_convergence_status(protocol,{}),
        scope='finite potential probes and pilot audit; no mode exclusion and no all-mode rate certificate'))
    write('complete.json',dict(completed=True,protocol_sha256=protocol_sha,
        pilot_controls=len(rows),all_mode_rate_converged=False))


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
