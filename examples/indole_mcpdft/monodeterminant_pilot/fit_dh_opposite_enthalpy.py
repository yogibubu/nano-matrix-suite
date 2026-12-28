"""Fit only DH opposite-spin correlation to G2 formation enthalpies.

HF and MP2 parallel fractions fixed at .20; PBE complements remain 1-b.
Frozen PBE20 orbitals/components and existing ZPE/thermal corrections only.
"""
import argparse
import json
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
from scipy.optimize import minimize_scalar
from run_g2_subset import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('benchmark',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    curve=json.loads((args.benchmark/'dh_correlation_fit_x20/result.json').read_text())
    source=json.loads((args.benchmark/'g2_1_3f12_extended/result.json').read_text())
    records=source['request']['geometry_and_thermochemistry_records'];rows=[]
    for r in curve['rows']:
        name=r['molecule'];d=records[name];elements=re.findall(r'[A-Z][a-z]?',d['symbols'])
        atom_h=sum(records[e]['enthalpy'] for e in elements)
        correction=d['ZPE']+d['thermal correction']-sum(records[e]['thermal correction'] for e in elements)
        np.testing.assert_allclose(r['reference_kcal_mol'],atom_h-d['enthalpy']+correction,rtol=0,atol=1e-10)
        de0=r['baseline_kcal_mol']+.2*r['response_kcal_mol_per_weight'][0]
        formation0=atom_h-de0+correction
        rows.append(dict(molecule=name,reference_DeltaHf_kcal_mol=d['enthalpy'],atomic_formation_enthalpy_sum=atom_h,
                         ZPE_thermal_atomization_correction=correction,baseline_DeltaHf_at_bos0=formation0,
                         response_DeltaHf_per_bos=-r['response_kcal_mol_per_weight'][1],reference_De=r['reference_kcal_mol']))
    baseline=np.array([r['baseline_DeltaHf_at_bos0'] for r in rows]);target=np.array([r['reference_DeltaHf_kcal_mol'] for r in rows]);a=np.array([r['response_DeltaHf_per_bos'] for r in rows])
    best=float(a@(target-baseline)/(a@a))
    np.testing.assert_allclose(best,np.linalg.lstsq(a[:,None],target-baseline,rcond=None)[0][0],rtol=0,atol=1e-12)
    bounded=float(np.clip(best,0,1))
    numerical=minimize_scalar(lambda b:np.sum((baseline+a*b-target)**2),bounds=(0,1),method='bounded',options={'xatol':1e-13})
    np.testing.assert_allclose(numerical.x,bounded,rtol=0,atol=1e-7)
    fits=[]
    for label,b in [('unrestricted',best),('convex_zero_one',bounded),('prior_20_30',.3)]:
        predicted=baseline+a*b;errors=predicted-target
        predictions=[]
        for r,v,e in zip(rows,predicted,errors):
            de=r['atomic_formation_enthalpy_sum']-v+r['ZPE_thermal_atomization_correction']
            np.testing.assert_allclose(de-r['reference_De'],-e,rtol=0,atol=1e-9)
            predictions.append(dict(molecule=r['molecule'],DeltaHf_kcal_mol=float(v),error_kcal_mol=float(e)))
        fits.append(dict(label=label,HF_exchange=.2,MP2_parallel=.2,MP2_antiparallel=b,PBE_parallel=.8,PBE_antiparallel=1-b,
                         MAE_kcal_mol=float(np.mean(abs(errors))),RMSE_kcal_mol=float(np.sqrt(np.mean(errors**2))),bias_kcal_mol=float(np.mean(errors)),predictions=predictions))
    request=dict(driver_sha256=sha(Path(__file__)),curve_sha256=sha(args.benchmark/'dh_correlation_fit_x20/result.json'),
                 source_sha256=sha(args.benchmark/'g2_1_3f12_extended/result.json'),criterion='Equal-weight squared formation enthalpy errors; same frozen G2 ZPE and thermal records',
                 fixed_exchange=.2,fixed_parallel=.2,optimized='opposite-spin MP2 with complementary PBE',temperature_kelvin=298.15,orbital_optimization=False)
    result=dict(request=request,host=platform.node(),rows=rows,fits=fits,
                 equivalence='With fixed ZPE/thermal and atomic reference enthalpies, DeltaHf error equals minus electronic atomization error. The least-squares optimum is identical in either representation.')
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'result.json').write_text(json.dumps(result,indent=2))
    for f in fits:print(f['label'],f['MP2_antiparallel'],f['MAE_kcal_mol'],f['RMSE_kcal_mol'],flush=True)


if __name__=='__main__':main()
