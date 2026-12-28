"""Optimize the two spin-correlation weights with fixed 20% exchange/orbitals.

Equal-weight least squares of the existing 55 electronic atomizations.
MP2 and PBE coefficients remain complementary in each channel. Both the
unrestricted optimum and the convex [0,1] control are reported, without
changing the frozen SCF wavefunctions or fitting any exchange coefficient.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
from scipy.optimize import lsq_linear

HA_KCAL=627.5094740631


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text())


def statistics(error):
    return dict(n=len(error),MAE_kcal_mol=float(np.mean(abs(error))),RMSE_kcal_mol=float(np.sqrt(np.mean(error**2))),
                bias_kcal_mol=float(np.mean(error)),maximum_kcal_mol=float(np.max(abs(error))))


def main():
    p=argparse.ArgumentParser();p.add_argument('benchmark',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    source=args.benchmark/'dh_20_36_3f12/result.json';scf_source=args.benchmark/'g2_1_3f12_extended/result.json'
    prior=read(source);scf=read(scf_source)
    assert prior['request']['source_result_sha256']==sha(scf_source)
    assert len(prior['atomization_rows'])==55
    points=prior['points'];rows=[]
    slopes={name:np.array([p['MP2_ss']-p['PBE_ss'],p['MP2_os']-p['PBE_os']]) for name,p in points.items()}
    for name,p in points.items():np.testing.assert_allclose(p['PBE20_energy_hartree']+slopes[name]@np.array([.2,.36]),p['energy_hartree'],rtol=0,atol=1e-10)
    for row in prior['atomization_rows']:
        name=row['molecule'];elements=re.findall(r'[A-Z][a-z]?',scf['request']['geometry_and_thermochemistry_records'][name]['symbols'])
        baseline=(sum(points[e]['PBE20_energy_hartree'] for e in elements)-points[name]['PBE20_energy_hartree'])*HA_KCAL
        response=(sum((slopes[e] for e in elements),np.zeros(2))-slopes[name])*HA_KCAL
        np.testing.assert_allclose(baseline-row['reference_atomization_kcal_mol'],row['PBE20_error_kcal_mol'],rtol=0,atol=1e-8)
        np.testing.assert_allclose(baseline+response@np.array([.2,.36])-row['reference_atomization_kcal_mol'],row['error_kcal_mol'],rtol=0,atol=1e-8)
        rows.append(dict(molecule=name,reference_kcal_mol=row['reference_atomization_kcal_mol'],baseline_kcal_mol=baseline,response_kcal_mol_per_weight=response.tolist()))
    baseline=np.array([r['baseline_kcal_mol'] for r in rows]);target=np.array([r['reference_kcal_mol'] for r in rows]);a=np.array([r['response_kcal_mol_per_weight'] for r in rows])
    assert np.linalg.matrix_rank(a)==2
    free=np.linalg.lstsq(a,target-baseline,rcond=None)[0]
    np.testing.assert_allclose(free,np.linalg.solve(a.T@a,a.T@(target-baseline)),rtol=0,atol=1e-11)
    np.testing.assert_allclose(a.T@(baseline+a@free-target),0,rtol=0,atol=1e-7)
    bounded=lsq_linear(a,target-baseline,bounds=(0,1),tol=1e-13,lsmr_tol=1e-14,max_iter=500)
    assert bounded.success
    fits=[]
    for label,weights in [('unrestricted',free),('convex_zero_one',bounded.x)]:
        predicted=baseline+a@weights;errors=predicted-target
        state_energies={name:float(p['PBE20_energy_hartree']+slopes[name]@weights) for name,p in points.items()}
        predictions=[]
        for row,value,error in zip(rows,predicted,errors):
            symbols=scf['request']['geometry_and_thermochemistry_records'][row['molecule']]['symbols'];elements=re.findall(r'[A-Z][a-z]?',symbols)
            check=(sum(state_energies[e] for e in elements)-state_energies[row['molecule']])*HA_KCAL
            np.testing.assert_allclose(check,value,rtol=0,atol=1e-7)
            predictions.append(dict(molecule=row['molecule'],atomization_kcal_mol=float(value),error_kcal_mol=float(error)))
        gradient=a.T@errors
        for i,w in enumerate(weights):
            if label=='convex_zero_one' and w<1e-8:assert gradient[i]>-1e-6
            elif label=='convex_zero_one' and w>1-1e-8:assert gradient[i]<1e-6
            else:assert abs(gradient[i])<1e-6
        fit=dict(label=label,weights=dict(HF_exchange=.2,PBE_exchange=.8,MP2_parallel=float(weights[0]),MP2_antiparallel=float(weights[1]),PBE_parallel=float(1-weights[0]),PBE_antiparallel=float(1-weights[1])),
                 weights_in_zero_one=bool(np.all((weights>=0)&(weights<=1))),statistics=statistics(errors),gradient=gradient.tolist(),predictions=predictions)
        if label=='unrestricted':
            q=np.linalg.qr(a,mode='reduced')[0];h=np.sum(q*q,axis=1);assert np.max(h)<1
            fit['leave_one_out_statistics']=statistics(errors/(1-h))
        fits.append(fit)
    request=dict(driver_sha256=sha(Path(__file__)),source_result_sha256=sha(source),source_scf_sha256=sha(scf_source),
                 HF_exchange=.2,PBE_exchange=.8,orbital_source='Original full-correlation PBE20 orbitals/eigenvalues unchanged',
                 criterion='Equal-weight least squares of 55 fixed-geometry electronic atomizations; two independent MP2 spin weights and complementary PBE correlation',
                 basis=prior['request']['basis'],parameter_fitting=True,exchange_fitting=False,orbital_optimization=False,
                 original_MP2_independent_checks=read(args.benchmark/'dh_20_36_3f12/independent_mp2_checks.json'))
    result=dict(request=request,host=platform.node(),design_rank=2,condition_number=float(np.linalg.cond(a)),observations=55,parameters=2,residual_degrees_of_freedom=53,
                baseline_PBE20=statistics(baseline-target),baseline_20_30=statistics(baseline+a@np.array([.2,.3])-target),
                baseline_20_36=statistics(baseline+a@np.array([.2,.36])-target),rows=rows,fits=fits,
                limitation='In-sample empirical fit, fixed basis/geometries/spins. Analytic leave-one-out applies only to unrestricted linear model. No derivation or transferability claim.')
    args.output.mkdir(parents=True,exist_ok=True);path=args.output/'result.json'
    if path.exists():assert read(path)==result
    else:path.write_text(json.dumps(result,indent=2))
    for fit in fits:print(fit['label'],json.dumps(fit['weights']),json.dumps(fit['statistics']),flush=True)


if __name__=='__main__':main()
