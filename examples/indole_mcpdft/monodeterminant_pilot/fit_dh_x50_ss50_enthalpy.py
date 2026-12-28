"""User-requested HF50/MP2ss50 double hybrid, OS fitted to formation enthalpy.

Reuse verified standard-PBE0-DH canonical orbitals (50% HF, 87.5% PBEc).
Reevaluate only PBE spin channels on their frozen density, reusing MP2 data.
No reoptimization, no overwritten checkpoints, no MC data in the fit.
"""
import argparse
import json
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
from scipy.optimize import minimize_scalar
from pyscf import dft, lib
from spin_pbe_scf import make_eval_xc
from run_g2_subset import sha, HA_KCAL


def read(path):
    return json.loads(path.read_text())


def statistics(error):
    return dict(n=len(error), MAE_kcal_mol=float(np.mean(abs(error))),
                RMSE_kcal_mol=float(np.sqrt(np.mean(error**2))),
                bias_kcal_mol=float(np.mean(error)), max_abs_kcal_mol=float(max(abs(error))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('benchmark', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip() == 'Mac15,14'
    lib.num_threads(8)
    folder = args.benchmark/'standard_pbe0_dh_control'
    previous = read(folder/'result.json')
    prior_checks = read(folder/'independent_checks.json')
    assert prior_checks['status'] == 'PASS'
    source = read(args.benchmark/'g2_1_3f12_extended/result.json')
    assert previous['request']['source_result_sha256'] == sha(args.benchmark/'g2_1_3f12_extended/result.json')
    args.output.mkdir(parents=True, exist_ok=True)
    request = dict(driver_sha256=sha(Path(__file__)), helper_sha256=sha(Path(__file__).with_name('spin_pbe_scf.py')),
                   prior_sha256=sha(folder/'result.json'), source_sha256=sha(args.benchmark/'g2_1_3f12_extended/result.json'),
                   HF_exchange=.50, MP2_parallel=.50, PBE_parallel=.50,
                   opposite='MP2 b and complementary PBE (1-b), fitted to equal-weight squared DeltaHf errors',
                   orbital_source='Frozen standard-PBE0-DH 50% HF/87.5% PBE correlation orbitals and eigenvalues',
                   basis=source['request']['basis'], grid_level=4, threads=8, orbital_optimization=False,
                   no_MC_training=True, previous_procedure_checks=prior_checks)
    identity = args.output/'request.json'
    if identity.exists():
        assert read(identity) == request
    else:
        identity.write_text(json.dumps(request, indent=2)+'\n')
    points = {}
    for name, old in previous['points'].items():
        chk = folder/name/'scf.chk'
        assert sha(chk) == old['checkpoint_sha256']
        output = args.output/(name+'.json')
        if output.exists():
            point = read(output)
            assert point['checkpoint_sha256'] == sha(chk)
            points[name] = point
            continue
        mol = lib.chkfile.load_mol(str(chk)); mol.verbose = 0
        mf = dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.__dict__.update(lib.chkfile.load(str(chk), 'scf'))
        mf.converged = True; mf.xc = previous['request']['xc']; mf.grids.level = 4
        dm = mf.make_rdm1()
        original = float(mf.energy_tot(dm=dm))
        np.testing.assert_allclose(original, old['SCF_energy_hartree'], rtol=0, atol=1e-8)
        ni = mf._numint
        ec = float((ni.nr_uks if mol.spin else ni.nr_rks)(mol,mf.grids,'GGA_C_PBE',dm)[1])
        weighted = dft.UKS(mol) if mol.spin else dft.RKS(mol)
        weighted.__dict__.update(lib.chkfile.load(str(chk), 'scf'))
        weighted.converged = True; weighted.grids = mf.grids; weighted.xc = 'HF'
        weighted.define_xc_(make_eval_xc(.5, 1., 0.), xctype='GGA', hyb=.5)
        parallel_only = float(weighted.energy_tot(dm=dm))
        # Native uniform PBE correlation gives an independent energy baseline.
        cl_x = original-.875*ec
        css = parallel_only-cl_x
        cos = ec-css
        baseline = cl_x+.5*css+cos+.5*old['MP2_ss']
        response = old['MP2_os']-cos
        weighted.define_xc_(make_eval_xc(.5, .5, .7), xctype='GGA', hyb=.5)
        native30 = float(weighted.energy_tot(dm=dm))+.5*old['MP2_ss']+.3*old['MP2_os']
        np.testing.assert_allclose(native30, baseline+.3*response, rtol=0, atol=1e-8)
        np.testing.assert_allclose(old['SCF_energy_hartree']+.125*(old['MP2_ss']+old['MP2_os']),old['energy_hartree'],rtol=0,atol=1e-10)
        assert sha(chk) == old['checkpoint_sha256']
        point = dict(name=name, checkpoint_sha256=sha(chk), PBE_ss=css, PBE_os=cos,
                     MP2_ss=old['MP2_ss'], MP2_os=old['MP2_os'],
                     baseline_bos0_hartree=baseline, response_hartree=response,
                     native30_error_hartree=abs(native30-baseline-.3*response))
        output.write_text(json.dumps(point, indent=2)+'\n'); points[name] = point
        print('CHANNELS COMPLETE', name, flush=True)
    records = source['request']['geometry_and_thermochemistry_records']; rows = []
    for old in previous['rows']:
        name = old['molecule']; record = records[name]
        elements = re.findall(r'[A-Z][a-z]?', record['symbols'])
        atomic_h = sum(records[e]['enthalpy'] for e in elements)
        correction = record['ZPE']+record['thermal correction']-sum(records[e]['thermal correction'] for e in elements)
        np.testing.assert_allclose(atomic_h-record['enthalpy']+correction,old['reference_atomization_kcal_mol'],rtol=0,atol=1e-10)
        atomization0 = (sum(points[e]['baseline_bos0_hartree'] for e in elements)-points[name]['baseline_bos0_hartree'])*HA_KCAL
        response = (sum(points[e]['response_hartree'] for e in elements)-points[name]['response_hartree'])*HA_KCAL
        rows.append(dict(molecule=name, baseline_DeltaHf=atomic_h-atomization0+correction,
                         response_DeltaHf=-response, target_DeltaHf=record['enthalpy']))
    baseline = np.array([r['baseline_DeltaHf'] for r in rows])
    response = np.array([r['response_DeltaHf'] for r in rows])
    target = np.array([r['target_DeltaHf'] for r in rows])
    b = float(response @ (target-baseline)/(response @ response))
    numerical = minimize_scalar(lambda x:np.sum((baseline+x*response-target)**2),bounds=(0,1),method='bounded',options={'xatol':1e-13})
    np.testing.assert_allclose(numerical.x,np.clip(b,0,1),rtol=0,atol=1e-7)
    fits = []
    for label,value in [('free',b),('bounded',float(np.clip(b,0,1))),('OS30_control',.30),('OS50_control',.50)]:
        prediction = baseline+value*response
        errors = prediction-target
        fit = dict(label=label, HF_exchange=.50, MP2_parallel=.50, MP2_antiparallel=value,
                   PBE_parallel=.50, PBE_antiparallel=1-value, statistics=statistics(errors),
                   predictions=[dict(molecule=r['molecule'],DeltaHf=float(v),error_kcal_mol=float(e)) for r,v,e in zip(rows,prediction,errors)])
        if label == 'free':
            leverage = response**2/(response @ response)
            fit['leave_one_out_statistics'] = statistics(errors/(1-leverage))
        fits.append(fit)
    result = dict(request=request, host=platform.node(), points=points, rows=rows, fits=fits,
                  native_max_error_hartree=max(p['native30_error_hartree'] for p in points.values()),
                  limitation='In-sample one-parameter empirical fit on G2-1 with frozen 3F12 basis orbitals from the verified standard control. No orbital-response, gradients or transferability claim. MC occupations and fitting data are excluded.')
    (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    for fit in fits:
        print(fit['label'],fit['MP2_antiparallel'],fit['statistics'],flush=True)


if __name__ == '__main__':
    main()
