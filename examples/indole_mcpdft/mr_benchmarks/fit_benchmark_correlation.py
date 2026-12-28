"""User-authorized excitation fit: fixed 20% exchange, one/two CAS spin weights.

Equal-weight least squares follows the demonstrated indole calibration.
Each profile has the same five atomic and three molecular transitions.
Atomic spaces vary (4/8 orbitals), molecular spaces stay as published.
No wavefunction optimization or fitting to atomization energies.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy.optimize import lsq_linear,minimize_scalar

EV=27.211386245981


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text())


def metrics(errors):
    errors=np.asarray(errors)
    return dict(n=len(errors),MAE_ev=float(np.mean(abs(errors))),RMSE_ev=float(np.sqrt(np.mean(errors**2))),
                bias_ev=float(np.mean(errors)),maximum_ev=float(np.max(abs(errors))))


def state(point):
    e=point['energies_hartree']
    response=np.array([point['Kss']-point['Css'],point['Kos']-point['Cos']])
    np.testing.assert_allclose(e['tPBE0'],.25*e['CASSCF']+.75*e['tPBE'],rtol=0,atol=1e-8)
    np.testing.assert_allclose(e['average20'],.2*e['CASSCF']+.8*e['tPBE'],rtol=0,atol=1e-8)
    np.testing.assert_allclose(e['ours20_30'],e['average20']+.1*response[1],rtol=0,atol=1e-8)
    return e['average20'],response


def fit(rows,free,scope):
    baseline=np.array([r['baseline20_ev'] for r in rows]);target=np.array([r['reference_ev'] for r in rows])
    response=np.array([r['response_ev_per_weight'] for r in rows]);a=response[:,free]
    assert np.linalg.matrix_rank(a)==len(free)
    delta=np.linalg.lstsq(a,target-baseline,rcond=None)[0]
    unrestricted=np.array([.2,.2]);unrestricted[free]+=(delta)
    # Also report the conventional convex-complement domain explicitly.
    bounded=lsq_linear(a,target-baseline,bounds=(-.2,.8),tol=1e-13,lsmr_tol=1e-14,max_iter=500)
    assert bounded.success
    weights=np.array([.2,.2]);weights[free]+=bounded.x
    if np.all((unrestricted>=0)&(unrestricted<=1)):
        np.testing.assert_allclose(weights,unrestricted,rtol=0,atol=1e-9)
        weights=unrestricted
        np.testing.assert_allclose(a.T@(baseline+response@(weights-.2)-target),0,rtol=0,atol=1e-8)
    if len(free)==1:
        direct=float(a[:,0]@(target-baseline)/(a[:,0]@a[:,0]))
        np.testing.assert_allclose(delta[0],direct,rtol=0,atol=1e-12)
        check=minimize_scalar(lambda d:float(np.sum((baseline+a[:,0]*d-target)**2)),bounds=(-.2,.8),method='bounded',options={'xatol':1e-13})
        np.testing.assert_allclose(check.x,weights[1]-.2,rtol=0,atol=1e-7)
    predicted=baseline+response@(weights-.2);errors=predicted-target
    pinv=np.linalg.pinv(a)
    sensitivity=.01*np.sum(abs(pinv),axis=1)
    results=[]
    for r,value,error in zip(rows,predicted,errors):
        results.append(dict(id=r['id'],species=r['species'],reference_ev=r['reference_ev'],fitted_ev=float(value),error_ev=float(error)))
    return dict(scope=scope,free_channels=['parallel' if i==0 else 'antiparallel' for i in free],
                weights=dict(exchange=.2,CAS_parallel=float(weights[0]),CAS_antiparallel=float(weights[1]),
                             on_top_exchange=.8,on_top_parallel=float(1-weights[0]),on_top_antiparallel=float(1-weights[1])),
                unrestricted_weights=unrestricted.tolist(),bounds=[0.,1.],bounded_solution=bool(np.any((unrestricted<0)|(unrestricted>1))),
                design_rank=int(np.linalg.matrix_rank(a)),condition_number=float(np.linalg.cond(a)),
                observations=len(rows),parameters=len(free),residual_degrees_of_freedom=len(rows)-len(free),
                statistics=metrics(errors),baseline_all20=metrics(baseline-target),
                baseline_20_30=metrics(baseline+.1*response[:,1]-target),
                baseline_tPBE0=metrics(np.array([r['tPBE0_ev'] for r in rows])-target),
                independent_target_plus_minus_0p01_ev_weight_half_width=sensitivity.tolist(),
                sensitivity_note='Deterministic local target sensitivity, not a statistical confidence interval.',predictions=results)


def main():
    p=argparse.ArgumentParser();p.add_argument('atoms',type=Path);p.add_argument('molecules',type=Path);p.add_argument('indole',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    atomic=read(args.atoms/'result.json');molecular=read(args.molecules/'result.json')
    profiles={};source_files=[args.atoms/'result.json',args.molecules/'result.json']
    for n in [4,8]:
        rows=[]
        for row in atomic['rows']:
            if row['ncas']!=n or row['atom']not in atomic['statistics_common_atoms']:continue
            paths=[args.atoms/row['atom']/str(n)/s/'result.json' for s in ['ground','excited']]
            source_files+=paths
            lo,hi=[state(read(path)) for path in paths]
            r=dict(id=row['atom'],species=row['atom'],kind='atomic',reference_ev=row['reference_ev'],
                   baseline20_ev=(hi[0]-lo[0])*EV,response_ev_per_weight=((hi[1]-lo[1])*EV).tolist(),tPBE0_ev=row['gaps_ev']['tPBE0'])
            np.testing.assert_allclose(r['baseline20_ev'],row['gaps_ev']['average20'],rtol=0,atol=1e-8);rows.append(r)
        for row in molecular['rows']:
            species=row['species'];ground='Ag' if species=='N2' else 'A1'
            upper={'1Sigma_u-':'Au','1Pi_g':'B2g','1A2_n_pi*':'A2'}[row['state']]
            paths=[args.molecules/species/s/'result.json' for s in [ground,upper]];source_files+=paths
            lo,hi=[state(read(path)) for path in paths]
            r=dict(id=species+'_'+row['state'],species=species,kind='molecular',reference_ev=row['reference_ev'],
                   baseline20_ev=(hi[0]-lo[0])*EV,response_ev_per_weight=((hi[1]-lo[1])*EV).tolist(),tPBE0_ev=row['gaps_ev']['tPBE0'])
            np.testing.assert_allclose(r['baseline20_ev'],row['gaps_ev']['average20'],rtol=0,atol=1e-8);rows.append(r)
        assert len(rows)==8
        fits=[]
        for scope,selection in [('pooled_8',rows),('atomic_5',[r for r in rows if r['kind']=='atomic']),('molecular_3',[r for r in rows if r['kind']=='molecular'])]:
            for free in [[1],[0,1]]:fits.append(fit(selection,free,scope))
        profiles[str(n)]=dict(rows=rows,fits=fits)
    # Reuse the same frozen indole response, excluded from current fit targets.
    old=read(args.indole/'spin_20_30_jun/result.json');sp=read(args.indole/'spin_pbe_controls_jun/result.json');ot=read(args.indole/'independent_spin_scaling_jun/result.json')
    source_files += [args.indole/'spin_20_30_jun/result.json',args.indole/'spin_pbe_controls_jun/result.json',args.indole/'independent_spin_scaling_jun/result.json']
    baseline=np.asarray(old['native_average_energies_hartree'])
    response=np.array([[k['same_spin_cumulant_interaction_hartree']-c['PBE_parallel'],k['opposite_spin_cumulant_interaction_hartree']-c['PBE_antiparallel']] for k,c in zip(sp['spin_interaction_diagnostics'],ot['on_top_channels'])])
    for profile in profiles.values():
        for f in profile['fits']:
            w=f['weights'];energy=baseline+response@np.array([w['CAS_parallel']-.2,w['CAS_antiparallel']-.2])
            gaps=(energy-energy[0])*EV
            f['indole_not_in_current_fit']=dict(Lb_ev=float(gaps[1]),La_ev=float(gaps[2]),gap_ev=float(gaps[2]-gaps[1]))
    request=dict(driver_sha256=sha(Path(__file__)),exchange=.2,criterion='Equal-weight least squares on excitation energies, same demonstrated linear frozen-state calibration.',
                 models=['Fixed CAS_parallel 0.20, optimize CAS_antiparallel','Optimize both CAS correlation weights'],coefficient_domain=[0.,1.],
                 profiles='Five common atomic transitions (4/8 orbitals) plus the same three molecular transitions; no duplicate transitions in each fit.',
                 excluded='Indole and unmatched Oplus CAS4/8 excluded from fit. Not complete SFAEE11/EE27.',
                 source_sha256={str(path):sha(path) for path in sorted(set(source_files))},orbital_optimization=False,
                 limitation='Empirical calibration on available subsets; no active-space law, independent validation or nonempirical derivation. Indole excluded here but used in earlier model development.')
    result=dict(request=request,host=platform.node(),profiles=profiles)
    args.output.mkdir(parents=True,exist_ok=True)
    output=args.output/'result.json'
    if output.exists():assert read(output)==result
    else:output.write_text(json.dumps(result,indent=2))
    for n,profile in profiles.items():
        for f in profile['fits']:print(n,f['scope'],len(f['free_channels']),json.dumps(f['weights']),json.dumps(f['statistics']),flush=True)


if __name__=='__main__':main()
