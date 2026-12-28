"""Finite, checkpoint-preserving assignment and window-edge controls on Oracle.

No electronic input, fitted parameter, ranking bias, or physical line strength
changes. Each continuation shares the original model and resumes its line list.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import socket
import time

import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_optical import harmonic_circular_spectrum
from matrix_trinity.vibronic_workflow import vibronic_json_value


def write(path, value):
    path.write_text(json.dumps(vibronic_json_value(value), indent=2, allow_nan=False)+'\n')


def count(checkpoint):
    with np.load(checkpoint) as z:
        return len(z['payload_norms'])


def key(line):
    return (tuple(line['initial_quanta']), tuple(line['final_quanta']))


def compare(left, right, limit=20):
    def ranked(report, field):
        w=report['windows'][0];by_id={x['transition_index']:x for x in w['assignments']}
        return [by_id[int(i)] for i in field(w)[:limit]]
    def assess(a,b):
        aa={key(x):x for x in a};bb={key(x):x for x in b};common=aa.keys() & bb.keys()
        component_error=0.;line_error=0.;frequency_error=0.
        for k in common:
            x,y=aa[k],bb[k]
            frequency_error=max(frequency_error,abs(x['wavenumber_cm']-y['wavenumber_cm']))
            line_error=max(line_error,float(np.max(abs(np.asarray(x['line_strengths'])-y['line_strengths']))))
            for name in ('FC','HT','interference'):
                component_error=max(component_error,float(np.max(abs(np.asarray(x['components'][name])-y['components'][name]))))
        return dict(top_count=limit,common_assignments=len(common),identical_set=aa.keys()==bb.keys(),
            identical_order=[key(x) for x in a]==[key(x) for x in b],
            maximum_frequency_change_cm=frequency_error,maximum_line_strength_change=line_error,
            maximum_FC_HT_interference_change=component_error)
    bank=lambda w:w['top_positive_bank_transition_indices']
    ecd=lambda w:w['top_observable_transition_indices'][2]
    return dict(positive_bank=assess(ranked(left,bank),ranked(right,bank)),
                ECD=assess(ranked(left,ecd),ranked(right,ecd)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('source_checkpoint',type=Path)
    p.add_argument('executable',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--maximum-transitions',type=int,default=12000000)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    out=a.output;out.mkdir(parents=True,exist_ok=True);checkpoint=out/'checkpoint'
    if not checkpoint.exists():shutil.copy2(a.source_checkpoint,checkpoint)
    z=np.load(a.root/'ecd/model.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['electric'],z['electric_gradient'])
    common=dict(electric_gradient=z['electric_gradient'],magnetic_gradient=z['magnetic_gradient'],
        method='TI',selection='targeted',selection_energy_bias_per_cm=.001,
        temperature_K=0.,gaussian_sigma_cm=100.,time_step_fs=.25,time_points=4097,
        maximum_integrals=32000000,selection_profile_points=129,selection_assignment_limit=50,
        checkpoint_path=checkpoint,resume=True,backend='cpp',native_executable=a.executable)
    reports={};cases={};profiles={}
    if (out/'profiles.npz').exists():
        with np.load(out/'profiles.npz') as saved:profiles={k:saved[k] for k in saved.files}
    plan=[('baseline',[30000.,33000.],.99,.02,.01,False),
          ('tight',[30000.,33000.],.995,.01,.005,True),
          ('expanded',[29750.,33250.],.995,.02,.01,True),
          ('expanded-central',[30000.,33000.],.995,.01,.005,False)]
    for name,window,fraction,peak,l1,extend in plan:
        saved=out/(name+'.json')
        if saved.exists() and name+'_x' in profiles:
            previous=json.loads(saved.read_text())
            if name=='baseline' or previous['diagnostics']['converged']:
                cases[name]=previous;reports[name]=json.loads((out/(name+'-assignments.json')).read_text())
                print(name,'restored completed control',flush=True);continue
            attempt=out/(name+'-attempt-'+str(previous['diagnostics']['evaluated_transitions'])+'.json')
            if not attempt.exists():shutil.copy2(saved,attempt)
        before=count(checkpoint);budget=a.maximum_transitions if extend else before
        start=time.perf_counter()
        result=harmonic_circular_spectrum(model,z['electric'],z['magnetic'],**common,
            selection_windows_cm=[window],target_fraction=fraction,
            selection_profile_peak_tolerance=peak,selection_profile_L1_tolerance=l1,
            maximum_transitions=budget,maximum_states=budget,
            selection_assignment_report_path=out/(name+'-assignments.json'))
        elapsed=time.perf_counter()-start;d=result['diagnostics'];t=d['targeted_selection']
        report=result['assignment_report'];reports[name]=report
        cases[name]=dict(window_cm=window,target_fraction=fraction,peak_tolerance=peak,L1_tolerance=l1,
            wall_seconds=elapsed,previous_transitions=before,new_transition_evaluations=d['evaluated_transitions']-before,
            diagnostics=d,report_file=name+'-assignments.json')
        write(out/(name+'.json'),cases[name])
        profiles[name+'_x']=t['profile_wavenumbers_cm'][0]
        profiles[name+'_TI']=t['ti_profiles'][0]
        profiles[name+'_TD']=t['reference_profiles'][0]
        print(name,json.dumps(dict(transitions=d['evaluated_transitions'],new=d['evaluated_transitions']-before,
            converged=d['converged'],recovery=np.asarray(t['bank_recovery_fraction']).tolist(),
            peak=np.asarray(t['profile_relative_peak_error']).tolist(),L1=np.asarray(t['profile_relative_L1_error']).tolist(),seconds=elapsed)),flush=True)
        np.savez_compressed(out/'profiles.npz',**profiles)
        del result;gc.collect()
    stability=compare(reports['baseline'],reports['tight'])
    edges=compare(reports['tight'],reports['expanded-central'])
    x=profiles['tight_x'];reference=profiles['tight_TD'];scale=np.max(abs(reference),axis=1)
    changes={}
    for name,left,right in [('tightening','baseline','tight'),('edge_expansion','tight','expanded-central')]:
        delta=profiles[left+'_TI']-profiles[right+'_TI']
        changes[name]=dict(relative_peak=np.max(abs(delta),axis=1)/scale,
            relative_L1=np.trapezoid(abs(delta),x,axis=1)/np.trapezoid(abs(reference),x,axis=1))
    all_stable=all(v['identical_set'] and v['maximum_frequency_change_cm']<1e-8
        and v['maximum_line_strength_change']<1e-14 and v['maximum_FC_HT_interference_change']<1e-14
        for check in (stability,edges) for v in check.values())
    summary=dict(schema='sati.targeted_ti.assignment_stability.v1',host=socket.getfqdn(),
        implementation_commit='f97ef55e',source_checkpoint=str(a.source_checkpoint),
        original_checkpoint_preserved=True,model_sha256=hashlib.sha256((a.root/'ecd/model.npz').read_bytes()).hexdigest(),
        operator_names=reports['tight']['observable_names'],temperature_K=0.,gaussian_sigma_cm=100.,
        profile_points=129,ranking_bias_per_cm=.001,new_electronic_jobs=0,
        maximum_transitions=a.maximum_transitions,maximum_integrals=32000000,
        cases=cases,assignment_stability=stability,edge_assignment_stability=edges,
        central_profile_changes=changes,
        passed=bool(all_stable and all(cases[name]['diagnostics']['converged'] for name in ('tight','expanded','expanded-central'))),
        scope='Same-model numerical window qualification; incremental continuation timings, not from-scratch costs.')
    write(out/'summary.json',summary);np.savez_compressed(out/'profiles.npz',**profiles)
    print('PASSED',summary['passed'],flush=True)
    if not summary['passed']:raise RuntimeError('Assignment or window-profile qualification failed; inspect individual checks')


if __name__=='__main__':main()
