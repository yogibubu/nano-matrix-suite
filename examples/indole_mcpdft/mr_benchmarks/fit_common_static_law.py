"""Control: one occupation-dependent coefficient shared by the state ensemble.

Use the mean of individual state descriptors, not the descriptor of an
ensemble-mixed density. The statewise diagnostic is preserved separately.
This tests whether failure is caused by changing the coefficient between
states and thus losing cancellation of absolute energy contributions.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from fit_static_occupation_law import read,sha,optimize,stats,EV


def main():
    p=argparse.ArgumentParser();p.add_argument('diagnostics',type=Path);p.add_argument('statewise',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    occupations=read(args.diagnostics/'occupations.json');prior=read(args.statewise/'result.json');states=occupations['states'];group_values={}
    for key,s in states.items():
        group=key.rsplit('/',1)[0];group_values.setdefault(group,[]).append(s['descriptor']['static_fraction'])
    common={g:float(np.mean(q)) for g,q in group_values.items()}
    rows=prior['rows'];baseline=np.array([r['baseline_bos0_ev'] for r in rows]);target=np.array([r['target_ev'] for r in rows]);weight=np.array([r['weight'] for r in rows])
    design=[]
    for r in rows:
        group=r['lower'].rsplit('/',1)[0];assert group==r['upper'].rsplit('/',1)[0]
        q=common[group];design.append(sum(r['response_ev'])*np.array([1-q,q]))
    a=np.asarray(design);assert np.linalg.matrix_rank(a)==2;fits=[]
    for kind in ['constant','bounded_law','unrestricted']:
        c=optimize(a,target-baseline,weight,kind);prediction=baseline+a@c
        result=dict(kind=kind,b_at_q0=float(c[0]),b_at_q1=float(c[1]),slope=float(c[1]-c[0]),training_statistics=stats(prediction-target,weight),
                    predictions=[dict(id=r['id'],predicted_ev=float(v),error_ev=float(v-r['target_ev'])) for r,v in zip(rows,prediction)],
                    ensemble_coefficients={g:float((1-q)*c[0]+q*c[1]) for g,q in common.items()})
        q=common['indole'];b=result['ensemble_coefficients']['indole'];energy={}
        for name in ['S0','Lb','La']:
            record=states['indole/'+name]['energy_record'];energy[name]=record['average20_energy']+(b-.2)*(record['Kos']-record['Cos'])
        result['indole_excluded_from_fit']=dict(common_q=q,common_coefficient=b,Lb_ev=(energy['Lb']-energy['S0'])*EV,La_ev=(energy['La']-energy['S0'])*EV,gap_ev=(energy['La']-energy['Lb'])*EV)
        if kind!='unrestricted':
            cv=np.empty(len(rows))
            for group in sorted({r['group'] for r in rows}):
                mask=np.array([r['group']!=group for r in rows]);f=optimize(a[mask],(target-baseline)[mask],weight[mask],kind);cv[~mask]=baseline[~mask]+a[~mask]@f
            result['leave_species_out_statistics']=stats(cv-target,weight)
        fits.append(result)
    output=dict(request=dict(driver_sha256=sha(Path(__file__)),statewise_sha256=sha(args.statewise/'result.json'),occupations_sha256=sha(args.diagnostics/'occupations.json'),
                reference='One common b for each atomic CAS/state pair, three N2 states, two H2CO states, and three indole states. Mean of state indices; no density mixing.',
                exchange=.2,CAS_parallel=.2,criterion=prior['request']['criterion'],training=prior['request']['training']),
                host=platform.node(),ensemble_descriptors=common,fits=fits,limitation='Additional diagnostic; not a new selected production functional. No fits to indole and no new wavefunction calculations.')
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'result.json').write_text(json.dumps(output,indent=2))
    for f in fits:print(f['kind'],f['b_at_q0'],f['b_at_q1'],f['training_statistics'],f.get('leave_species_out_statistics'),f['indole_excluded_from_fit'],flush=True)


if __name__=='__main__':main()
