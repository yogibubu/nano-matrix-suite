"""Test a predeclared occupation-dependent opposite-spin mixing law.

Exchange and CAS parallel stay .20. The published occupation indices define
q=IND/(IND+ID), and b(q)=(1-q)*u+q*v is one shared state-functional law.
Fit benchmark only, with each atomic transition split over its two CAS sizes;
indole is excluded. Species-grouped cross-validation keeps both CAS sizes and
both N2 transitions together. No descriptor search or indole-target fitting.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy.optimize import lsq_linear

EV=27.211386245981


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text())


def state(s):
    r=s['energy_record'];q=s['descriptor']['static_fraction']
    base=r.get('average20_energy',r.get('energies_hartree',{}).get('average20'))
    d=r['Kos']-r['Cos']
    return base-.2*d,np.array([(1-q)*d,q*d])


def stats(error,weight):
    return dict(n=len(error),weight_sum=float(sum(weight)),MAE_ev=float(weight@abs(error)/sum(weight)),
                RMSE_ev=float(np.sqrt(weight@(error**2)/sum(weight))),bias_ev=float(weight@error/sum(weight)),max_abs_ev=float(max(abs(error))))


def optimize(a,y,w,kind):
    if kind=='constant':
        x=a.sum(axis=1);value=float((w*x)@y/((w*x)@x));return np.repeat(np.clip(value,0,1),2)
    aw=a*np.sqrt(w)[:,None];yw=y*np.sqrt(w)
    free=np.linalg.lstsq(aw,yw,rcond=None)[0]
    if kind=='unrestricted':return free
    fit=lsq_linear(aw,yw,bounds=(0,1),tol=1e-13,lsmr_tol=1e-14,max_iter=500)
    assert fit.success
    if np.all((free>=0)&(free<=1)):np.testing.assert_allclose(fit.x,free,rtol=0,atol=1e-8)
    return fit.x


def main():
    p=argparse.ArgumentParser()
    for arg in ['diagnostics','atoms','molecules','indole','output']:p.add_argument(arg,type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    descriptor=read(args.diagnostics/'occupations.json');states=descriptor['states'];atoms=read(args.atoms/'result.json');mols=read(args.molecules/'result.json')
    rows=[]
    def add(key,group,lower,upper,target,weight,expected):
        e0,a0=state(states[lower]);e1,a1=state(states[upper]);baseline=(e1-e0)*EV;response=(a1-a0)*EV
        np.testing.assert_allclose(baseline+response@np.repeat(.2,2),expected['average20'],rtol=0,atol=1e-8)
        np.testing.assert_allclose(baseline+response@np.repeat(.3,2),expected['ours20_30'],rtol=0,atol=1e-8)
        rows.append(dict(id=key,group=group,lower=lower,upper=upper,target_ev=target,weight=weight,baseline_bos0_ev=baseline,response_ev=response.tolist(),tPBE0_ev=expected['tPBE0']))
    for r in atoms['rows']:
        if r['atom']not in atoms['statistics_common_atoms']:continue
        prefix='atomic/'+r['atom']+'/'+str(r['ncas'])+'/'
        add(r['atom']+'_'+str(r['ncas']),r['atom'],prefix+'ground',prefix+'excited',r['reference_ev'],.5,r['gaps_ev'])
    for r in mols['rows']:
        prefix='molecular/'+r['species']+'/'
        lower='Ag' if r['species']=='N2' else 'A1';upper={'1Sigma_u-':'Au','1Pi_g':'B2g','1A2_n_pi*':'A2'}[r['state']]
        add(r['species']+'_'+r['state'],r['species'],prefix+lower,prefix+upper,r['reference_ev'],1.,r['gaps_ev'])
    assert len(rows)==13 and sum(r['weight'] for r in rows)==8
    baseline=np.array([r['baseline_bos0_ev'] for r in rows]);a=np.array([r['response_ev'] for r in rows]);target=np.array([r['target_ev'] for r in rows]);w=np.array([r['weight'] for r in rows])
    assert np.linalg.matrix_rank(a)==2
    fits=[]
    for kind in ['constant','bounded_law','unrestricted']:
        coefficients=optimize(a,target-baseline,w,kind)
        predictions=baseline+a@coefficients;error=predictions-target
        record=dict(kind=kind,b_at_q0=float(coefficients[0]),b_at_q1=float(coefficients[1]),slope=float(coefficients[1]-coefficients[0]),training_statistics=stats(error,w),predictions=[])
        for r,v,e in zip(rows,predictions,error):record['predictions'].append(dict(id=r['id'],predicted_ev=float(v),error_ev=float(e)))
        record['state_coefficients']={key:float((1-s['descriptor']['static_fraction'])*coefficients[0]+s['descriptor']['static_fraction']*coefficients[1]) for key,s in states.items()}
        energy={key:float(state(s)[0]+state(s)[1]@coefficients) for key,s in states.items()}
        gap=np.array([(energy['indole/'+name]-energy['indole/S0'])*EV for name in ['Lb','La']])
        indole_target=read(args.indole/'spin_20_30_jun/result.json')['request']['targets']
        record['indole_excluded_from_fit']=dict(Lb_ev=float(gap[0]),La_ev=float(gap[1]),gap_ev=float(gap[1]-gap[0]),
                error_ev=[float(gap[0]-indole_target['Lb_ev']),float(gap[1]-indole_target['La_ev'])],state_coefficients={key:record['state_coefficients'][key] for key in ['indole/S0','indole/Lb','indole/La']})
        if kind!='unrestricted':
            cv=np.empty(len(rows))
            for group in sorted({r['group'] for r in rows}):
                keep=np.array([r['group']!=group for r in rows]);c=optimize(a[keep],(target-baseline)[keep],w[keep],kind)
                cv[~keep]=baseline[~keep]+a[~keep]@c
            record['leave_species_out_statistics']=stats(cv-target,w)
        fits.append(record)
    np.testing.assert_array_less(fits[1]['training_statistics']['RMSE_ev'],fits[0]['training_statistics']['RMSE_ev']+1e-10)
    result=dict(request=dict(driver_sha256=sha(Path(__file__)),occupation_sha256=sha(args.diagnostics/'occupations.json'),
                descriptor='I_ND/(I_ND+I_D) from spin-natural occupations, DOI 10.1039/C6CP03072F',law='b(q)=(1-q)u+qv',exchange=.2,CAS_parallel=.2,
                training='Benchmark only, 5 atomic transitions at two CAS sizes weighted half each plus 3 molecular transitions; 8 effective transition weights. Indole excluded.',
                criterion='Weighted squared excitation errors',orbital_optimization=False),host=platform.node(),rows=rows,fits=fits,
                design_condition_number=float(np.linalg.cond(a*np.sqrt(w)[:,None])),
                baseline_20_30=stats(baseline+a@np.repeat(.3,2)-target,w),baseline_tPBE0=stats(np.array([r['tPBE0_ev'] for r in rows])-target,w),
                limitation='Occupation diagnostics are proxies, not unique static energies. A global scalar law need not be size consistent. Calibrated frozen-state energy model, not derivatives/MS-Hamiltonian or a universal law. References and geometry/basis limitations unchanged.')
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'result.json').write_text(json.dumps(result,indent=2))
    for f in fits:print(f['kind'],f['b_at_q0'],f['b_at_q1'],f['training_statistics'],f.get('leave_species_out_statistics'),f['indole_excluded_from_fit'],flush=True)


if __name__=='__main__':main()
