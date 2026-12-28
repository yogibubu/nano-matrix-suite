"""Optimize tied HF/MP2 parallel weight and OS on verified frozen 50% orbitals.

E=E(PBE50/fullC)+(a-.5)(ExHF-ExPBE)+a(MP2ss-PBEss)+b(MP2os-PBEos).
Two energy coefficients only; no orbital fitting, no new SCF or MP2 job.
"""
import argparse
import json
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
from scipy.optimize import lsq_linear
from pyscf import dft, lib
from spin_pbe_scf import make_eval_xc
from run_g2_subset import sha, HA_KCAL


def read(path):
    return json.loads(path.read_text())


def stats(error):
    return dict(n=len(error),MAE_kcal_mol=float(np.mean(abs(error))),
                RMSE_kcal_mol=float(np.sqrt(np.mean(error**2))),bias_kcal_mol=float(np.mean(error)),
                max_abs_kcal_mol=float(max(abs(error))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('benchmark',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip() == 'Mac15,14'
    lib.num_threads(8)
    fixed_file = args.benchmark/'dh_x50_ss50_enthalpy/result.json'
    fixed = read(fixed_file)
    checks = read(fixed_file.parent/'native_validation.json')
    assert checks['status'] == 'PASS' and checks['fit_sha256'] == sha(fixed_file)
    standard = read(args.benchmark/'standard_pbe0_dh_control/result.json')
    source = read(args.benchmark/'g2_1_3f12_extended/result.json')
    args.output.mkdir(parents=True,exist_ok=True)
    request = dict(driver_sha256=sha(Path(__file__)),functional_helper_sha256=sha(Path(__file__).with_name('spin_pbe_scf.py')),
                   fixed50_sha256=sha(fixed_file),standard_sha256=sha(args.benchmark/'standard_pbe0_dh_control/result.json'),
                   thermochemistry_sha256=sha(args.benchmark/'g2_1_3f12_extended/result.json'),
                   constraint='HF_exchange=MP2_parallel=a; independently fitted MP2_antiparallel=b; complementary PBE weights',
                   orbital_source=fixed['request']['orbital_source'],orbital_optimization=False,
                   criterion='Equal-weight squared formation enthalpy errors on the unchanged 55 G2 molecules',
                   grid_level=4,threads=8,basis=fixed['request']['basis'],no_MC_training=True)
    identity = args.output/'request.json'
    if identity.exists():assert read(identity) == request
    else:identity.write_text(json.dumps(request,indent=2)+'\n')
    points = {}
    for name,old in fixed['points'].items():
        chk = args.benchmark/'standard_pbe0_dh_control'/name/'scf.chk'
        assert sha(chk) == old['checkpoint_sha256']
        output = args.output/(name+'.json')
        if output.exists():
            point=read(output); assert point['checkpoint_sha256']==sha(chk)
            points[name]=point; continue
        mol=lib.chkfile.load_mol(str(chk));mol.verbose=0
        mf=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.__dict__.update(lib.chkfile.load(str(chk),'scf'))
        mf.converged=True;mf.grids.level=4;mf.xc=standard['request']['xc']
        dm=mf.make_rdm1();vj,k=mf.get_jk(mol,dm)
        ex_hf=float(-.5*np.einsum('sij,sji->',k,dm)) if mol.spin else float(-.25*np.einsum('ij,ji->',k,dm))
        ni=mf._numint
        ex_pbe=float((ni.nr_uks if mol.spin else ni.nr_rks)(mol,mf.grids,'GGA_X_PBE',dm)[1])
        dx=ex_hf-ex_pbe
        pbe50full=standard['points'][name]['SCF_energy_hartree']+.125*(old['PBE_ss']+old['PBE_os'])
        baseline=pbe50full-.5*dx
        response=[dx+old['MP2_ss']-old['PBE_ss'],old['MP2_os']-old['PBE_os']]
        np.testing.assert_allclose(baseline+.5*response[0],old['baseline_bos0_hartree'],rtol=0,atol=1e-10)
        mf.define_xc_(make_eval_xc(.4,.6,.7),xctype='GGA',hyb=.4)
        native=float(mf.energy_tot(dm=dm))+.4*old['MP2_ss']+.3*old['MP2_os']
        expected=baseline+np.array(response)@np.array([.4,.3])
        np.testing.assert_allclose(native,expected,rtol=0,atol=1e-8)
        assert sha(chk)==old['checkpoint_sha256']
        point=dict(name=name,checkpoint_sha256=sha(chk),HF_exchange_energy=ex_hf,PBE_exchange_energy=ex_pbe,
                   baseline_a0_b0_hartree=baseline,response_hartree=response,native40_30_error_hartree=abs(native-expected))
        output.write_text(json.dumps(point,indent=2)+'\n');points[name]=point
        print('EXCHANGE COMPLETE',name,flush=True)
    records=source['request']['geometry_and_thermochemistry_records'];rows=[]
    for r in fixed['rows']:
        name=r['molecule'];d=records[name];elements=re.findall(r'[A-Z][a-z]?',d['symbols'])
        atom_h=sum(records[e]['enthalpy'] for e in elements)
        correction=d['ZPE']+d['thermal correction']-sum(records[e]['thermal correction'] for e in elements)
        de0=(sum(points[e]['baseline_a0_b0_hartree'] for e in elements)-points[name]['baseline_a0_b0_hartree'])*HA_KCAL
        response=(sum((np.array(points[e]['response_hartree']) for e in elements),np.zeros(2))-points[name]['response_hartree'])*HA_KCAL
        rows.append(dict(molecule=name,baseline_DeltaHf=atom_h-de0+correction,response_DeltaHf=(-response).tolist(),target_DeltaHf=d['enthalpy']))
    baseline=np.array([r['baseline_DeltaHf'] for r in rows]);target=np.array([r['target_DeltaHf'] for r in rows]);a=np.array([r['response_DeltaHf'] for r in rows])
    assert np.linalg.matrix_rank(a)==2
    free=np.linalg.lstsq(a,target-baseline,rcond=None)[0]
    bounded=lsq_linear(a,target-baseline,bounds=(0,1),tol=1e-13,lsmr_tol=1e-14,max_iter=500)
    assert bounded.success
    # Confirm the previous one-parameter fit exactly on these independently assembled rows.
    b=float(a[:,1]@(target-baseline-.5*a[:,0])/(a[:,1]@a[:,1]))
    np.testing.assert_allclose(b,fixed['fits'][0]['MP2_antiparallel'],rtol=0,atol=1e-9)
    fits=[]
    for label,coeff in [('free',free),('bounded',bounded.x),('previous_fixed50',np.array([.5,b]))]:
        prediction=baseline+a@coeff;error=prediction-target
        fit=dict(label=label,HF_exchange=float(coeff[0]),MP2_parallel=float(coeff[0]),MP2_antiparallel=float(coeff[1]),
                 PBE_exchange=float(1-coeff[0]),PBE_parallel=float(1-coeff[0]),PBE_antiparallel=float(1-coeff[1]),
                 statistics=stats(error),predictions=[dict(molecule=r['molecule'],DeltaHf=float(v),error_kcal_mol=float(e)) for r,v,e in zip(rows,prediction,error)])
        if label=='free':
            np.testing.assert_allclose(a.T@error,0,rtol=0,atol=1e-7)
            q=np.linalg.qr(a,mode='reduced')[0];h=np.sum(q*q,axis=1)
            fit['leave_one_out_statistics']=stats(error/(1-h))
        fits.append(fit)
    assert fits[0]['statistics']['RMSE_kcal_mol']<=fits[2]['statistics']['RMSE_kcal_mol']+1e-8
    if np.all((free>=0)&(free<=1)):np.testing.assert_allclose(free,bounded.x,rtol=0,atol=1e-9)
    result=dict(request=request,host=platform.node(),points=points,rows=rows,fits=fits,
                design_condition_number=float(np.linalg.cond(a)),native_max_error_hartree=max(p['native40_30_error_hartree'] for p in points.values()),
                limitation='Two-parameter empirical energy fit on frozen standard-PBE0-DH orbitals. Optimized final exchange does not change the generating orbitals. No self-consistent refit or independent benchmark validation. MC model and its coefficients are unchanged.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    for f in fits:print(f['label'],f['HF_exchange'],f['MP2_antiparallel'],f['statistics'],f.get('leave_one_out_statistics'),flush=True)


if __name__=='__main__':main()
