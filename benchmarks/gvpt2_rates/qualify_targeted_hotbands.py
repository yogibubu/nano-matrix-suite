"""Qualify target-directed fixed-GVPT2 subspaces on supplied hot-band data."""
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

CODE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, SonicGVPT2Result
from matrix_trinity.targeted_polyads import refine_sonic_gvpt2_polyads, _encode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('field','checkpoint','assignments','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--amplitude-tolerance',type=float,default=.1)
    parser.add_argument('--energy-tolerance-cm',type=float,default=.01)
    parser.add_argument('--wavefunction-tolerance',type=float,default=.01)
    parser.add_argument('--max-quanta',type=int,default=6)
    parser.add_argument('--max-states',type=int,default=512)
    parser.add_argument('--max-iterations',type=int,default=12)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--rates',action='store_true')
    parser.add_argument('--warm-start-checkpoint',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    started=perf_counter()
    checkpoint=json.loads(args.checkpoint.read_text())
    assignments=json.loads(args.assignments.read_text())
    identity={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
              [('field',args.field),('assignments',args.assignments),('seed_checkpoint',args.checkpoint)]}
    if (identity['field']!=checkpoint['identity']['field_sha256']
            or identity['assignments']!=checkpoint['identity']['assignments_sha256']):
        raise ValueError('field/assignments differ from seed checkpoint')
    data=np.load(args.field)
    field=SonicVPT2Input(*(data[k] for k in ('f2','f3','f4','g0','g1','g2')),0.,
                         quartic_coverage=assignments['quartic_coverage'])
    n=len(data['frequencies_cm'])
    def occupation(label):
        value=np.zeros(n,int)
        value[assignments['modes_one_based'][label]-1]=1
        return value
    targets={(0,)*n}
    for case in assignments['sequences']:
        a,b=occupation(case['carrier']),occupation(case['spectator'])
        targets.update(map(tuple,(a,b,a+b)))
    old=checkpoint['result']
    old_states=tuple(map(tuple,old['states']))
    components=[{old_states[i] for i in block['indices']} for block in old['blocks']
                if any(old_states[i] in targets for i in block['indices'])]
    grouped=set().union(*components) if components else set()
    components.extend({state} for state in sorted(targets-grouped))
    identity['curvilinear_solver']=hashlib.sha256((CODE/'packages/matrix-trinity/src/matrix_trinity/curvilinear_vpt2.py').read_bytes()).hexdigest()
    target_order=sorted(targets)
    energy_combinations=[]
    for case in assignments['sequences']:
        a,b=occupation(case['carrier']),occupation(case['spectator'])
        weights=np.zeros(len(target_order))
        for state,coefficient in ((a+b,1),(b,-1),(a,-1),(np.zeros(n,int),1)):
            weights[target_order.index(tuple(state))]+=coefficient
        energy_combinations.append(weights)
    values=dict(old)
    for key in ('frequencies_cm','deperturbed_cm','energies_cm','fundamentals_cm'):
        values[key]=np.asarray(values[key])
    values['states']=tuple(map(tuple,values['states']))
    values['blocks']=tuple(values['blocks'])
    values['resonances']=tuple(values['resonances'])
    seed_reference=SonicGVPT2Result(**values)
    operator_options=old['diagnostics'].get('effective_operator_profile')
    if operator_options is None:
        seed_controls=checkpoint['identity']['controls']
        operator_options={key:seed_controls.get(key,default) for key,default in dict(
            resonance_policy='gdv',fermi_window_cm=200.,dd_window_cm=100.,martin_threshold_cm=1.,
            numerical_zero_cm=.01,denominator_tolerance_cm=1e-6,polyad_excluded_modes=(),
            resonance_criteria=None).items()}
    print('Production polyad refinement:' ,len(targets),'targets;',sum(map(len,components)),'reference seed states; warm support reused when supplied',flush=True)
    refined,result=refine_sonic_gvpt2_polyads(field,seed_reference,target_states=target_order,
        require_convergence=False,return_state=True,
        allow_reduced_quartic_model=assignments['quartic_coverage']=='semidiagonal',
        energy_tolerance_cm=args.energy_tolerance_cm,wavefunction_tolerance=args.wavefunction_tolerance,
        external_amplitude_tolerance=args.amplitude_tolerance,maximum_states=args.max_states,
        maximum_quanta=args.max_quanta,maximum_iterations=args.max_iterations,batch_size=args.batch_size,
        checkpoint_path=args.output/'closure_checkpoint.json',energy_combinations=energy_combinations,
        warm_start_checkpoint=args.warm_start_checkpoint,
        operator_options=operator_options)
    tracked={tuple(row['target']):row for row in result['tracked_states']}
    ground=tracked[(0,)*n]['energy_cm']
    rows=[]
    for case in assignments['sequences']:
        a,b=occupation(case['carrier']),occupation(case['spectator'])
        ea,eb,eu=(tracked[tuple(s)]['energy_cm'] for s in (a,b,a+b))
        spacing=float(eu-eb-ea+ground)
        rows.append(dict(label=case['label'],spacing_cm=spacing,
            experimental_spacing_cm=case['experimental_spacing_cm'],
            spacing_error_cm=spacing-case['experimental_spacing_cm'],
            carrier_cm=float(ea-ground)))
    if args.rates and result['converged']:
        from matrix_trinity.gvpt2_rates import gvpt2_rate_reference
        from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
        states=refined.states
        indices={state:i for i,state in enumerate(states)}
        energies=refined.energies_cm
        pairs=[]
        for case in assignments['sequences']:
            a,b=occupation(case['carrier']),occupation(case['spectator'])
            pairs.extend(((indices[tuple(a)],indices[(0,)*n]),(indices[tuple(a+b)],indices[tuple(b)])))
        unique,inverse=np.unique(np.asarray(pairs,int),axis=0,return_inverse=True)
        print('Contracting',len(unique),'targeted-reference rates',flush=True)
        rate_path=args.output/'selected_rate_reference.json'
        from matrix_trinity.gvpt2_rates import GVPT2RateReference
        if rate_path.exists():
            reference=GVPT2RateReference.load(rate_path)
            if (reference.coordinate_id!='saved-modal-field:'+identity['field']
                    or not np.array_equal(reference.occupations,states)
                    or not np.array_equal(reference.pairs,unique)
                    or not np.array_equal(reference.energies_cm,energies)):
                raise ValueError('cached targeted rates do not match closure')
        else:
            reference=gvpt2_rate_reference(refined,field,
                SonicPropertyDerivatives(data['d1'],data['d2'],data['d3']),unique,
                coordinate_id='saved-modal-field:'+identity['field'],allowed=np.ones(len(unique),bool),
                provenance=dict(reference='target-directed fixed GVPT2 polyads',identity=identity))
            reference.save(rate_path)
        for i,row in enumerate(rows):
            cold,hot=reference.rates_s_inverse[inverse[2*i:2*i+2]]
            row.update(cold_A_s_inverse=float(cold),hot_A_s_inverse=float(hot))
    report=dict(schema='matrix.trinity.targeted-hotband-qualification.v1',identity=identity,
        converged=result['converged'],reason=result['reason'],history=result['history'],
        workspace_cache=result.get('workspace_cache'),
        sequences=rows,spacing_rmse_cm=float(np.sqrt(np.mean([r['spacing_error_cm']**2 for r in rows]))),
        seconds=perf_counter()-started,resumed=result['resumed'],
        scope='Fixed GVPT2 operator Fermi/DD closure with requested hot-band spacing and contact-frame vector criteria; declared source quartic coverage.')
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2,default=_encode,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,default=_encode),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
