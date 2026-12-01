"""Reevaluate acquired polyad supports with a replacement harmonic field."""
from pathlib import Path
from dataclasses import asdict
from time import perf_counter
import argparse
import hashlib
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

CODE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2
from matrix_trinity.targeted_polyads import refine_sonic_gvpt2_polyads,_encode,_decode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('field-directory','support-checkpoint','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--support-provenance',type=Path)
    parser.add_argument('--reuse-pending-support',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    started=perf_counter()
    arrays=np.load(args.field_directory/'dual_level_field.npz')
    assignments=json.loads((args.field_directory/'assignments.json').read_text())
    provenance=json.loads((args.field_directory/'provenance.json').read_text())
    mode_map=np.asarray(provenance['mode_map_low_to_high_one_based'])-1
    source=json.loads(args.support_checkpoint.read_text(),object_hook=_decode)
    if args.support_provenance is not None:
        previous=json.loads(args.support_provenance.read_text())
        old_map=np.asarray(previous['mode_map_low_to_high_one_based'])-1
        transfer=np.empty_like(mode_map);transfer[old_map]=mode_map
        mode_map=transfer
    if args.reuse_pending_support:
        if source['finished']:
            acquired=[model['states'] for model in source['result']['models']]
        else:
            acquired=source['pending_components']
    else:
        if not source['finished'] or not source['result']['converged']:
            raise ValueError('qualified support required, or explicit reuse-pending-support')
        acquired=[model['states'] for model in source['result']['models']]
    def mapped(state):
        result=np.zeros(len(state),int)
        result[mode_map]=state
        return tuple(result)
    groups=[{mapped(s) for s in group} for group in acquired]
    n=len(mode_map)
    required={(0,)*n,*[tuple(int(i==j) for i in range(n)) for j in range(n)]}
    candidates=tuple(sorted(set().union(*groups,required)))
    def occupation(label):
        v=np.zeros(n,int);v[assignments['modes_one_based'][label]-1]=1
        return v
    targets={(0,)*n}
    for row in assignments['sequences']:
        a,b=occupation(row['carrier']),occupation(row['spectator'])
        targets.update(map(tuple,(a,b,a+b)))
    targets=tuple(sorted(targets))
    combinations=[]
    for row in assignments['sequences']:
        a,b=occupation(row['carrier']),occupation(row['spectator'])
        weights=np.zeros(len(targets))
        for state,value in ((a+b,1),(a,-1),(b,-1),(np.zeros(n,int),1)):
            weights[targets.index(tuple(state))]+=value
        combinations.append(weights)
    field=SonicVPT2Input(*(arrays[k] for k in ('f2','f3','f4','g0','g1','g2')),
        float(arrays['pseudopotential_cm']) if 'pseudopotential_cm' in arrays else 0.,
                         quartic_coverage=assignments['quartic_coverage'],
        symmetry_actions=tuple(arrays['symmetry_actions']) if 'symmetry_actions' in arrays else None,
        symmetry_tolerance=float(arrays['symmetry_tolerance']) if 'symmetry_tolerance' in arrays else 1e-7)
    workspace={}
    print('Reusing',sum(map(len,groups)),'acquired products;',len(candidates),'reference products;',len(targets),'targets',flush=True)
    reference=solve_sonic_gvpt2(field,candidate_states=candidates,max_quanta=6,max_mode_quanta=6,
        max_states=512,resonance_policy='gdv',_workspace=workspace)
    print('Reference assembled in',round(perf_counter()-started,2),'s',flush=True)
    refined,qualification=refine_sonic_gvpt2_polyads(field,reference,target_states=targets,
        seed_components=groups,_operator_workspace=workspace,
        allow_reduced_quartic_model=field.quartic_coverage!='complete',
        maximum_mode_quanta=6,maximum_quanta=6,maximum_states=512,maximum_iterations=12,
        batch_size=2,energy_tolerance_cm=.01,wavefunction_tolerance=.01,
        external_amplitude_tolerance=.1,energy_combinations=combinations,
        checkpoint_path=args.output/'closure_checkpoint.json',return_state=True,require_convergence=False)
    (args.output/'native_reference.json').write_text(json.dumps(asdict(refined),default=_encode)+'\n')
    indices={state:i for i,state in enumerate(refined.states)}
    energies=refined.energies_cm
    rows=[]
    for row in assignments['sequences']:
        a,b=occupation(row['carrier']),occupation(row['spectator'])
        ea,eb,eu=(float(energies[indices[tuple(s)]]) for s in (a,b,a+b))
        spacing=eu-eb-ea
        rows.append(dict(label=row['label'],carrier_cm=ea,carrier_error_cm=ea-row['experimental_carrier_cm'],
            spacing_cm=spacing,experimental_spacing_cm=row['experimental_spacing_cm'],
            spacing_error_cm=spacing-row['experimental_spacing_cm']))
    report=dict(schema='matrix.trinity.dual-level-hotbands.v1',
        field_provenance=provenance,source_support_sha256=hashlib.sha256(args.support_checkpoint.read_bytes()).hexdigest(),
        converged=qualification['converged'],reason=qualification['reason'],history=qualification['history'],
        sequences=rows,spacing_rmse_cm=float(np.sqrt(np.mean([r['spacing_error_cm']**2 for r in rows]))),
        seconds=perf_counter()-started)
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2,default=_encode,allow_nan=False)+'\n')
    print(json.dumps(dict(converged=report['converged'],reason=report['reason'],seconds=report['seconds'],
        spacing_rmse_cm=report['spacing_rmse_cm'],last=report['history'][-1],sequences=rows),default=_encode),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
