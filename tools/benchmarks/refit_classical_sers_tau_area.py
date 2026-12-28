"""Constrained two-parameter classical SERS calibration on saved references.

Reuses TRINITY's quadrupolar atomistic response and Raman contraction. Only the
material relaxation time and effective transfer area change; no SCF is run.
"""
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
import yaml
from scipy.optimize import minimize
from matrix_trinity.omega_fqfmu import published_material
from matrix_trinity.omega_quadrupoles import omega_fqfmu_quadrupole_fields
from matrix_trinity.sers import sers_stokes_lines

HARTREE_EV=27.211386245988
HARTREE_NM=45.5633525


def write(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main(args):
    if platform.node()!='oracle.sns.it':raise RuntimeError('Run the fit on the verified compute host')
    start=time.monotonic();root=args.fields;out=args.output;out.mkdir(parents=True,exist_ok=True)
    metal=args.metal;original=published_material(metal)
    if not np.isfinite(args.tau_upper_factor) or args.tau_upper_factor<1:
        raise ValueError('Require a finite relaxation-time upper factor of at least one')
    with np.load(args.publication/'pyridine'/metal/'fields.npz') as z:
        xyz=z['metal_bohr'];probe=z['probe_bohr'];waves=z['wavelength_nm']
    with np.load(root/metal/'refit/observations.npz') as z:
        reference_fields=z['target_fields'][:,0];tensors=z['raman_tensors'];normal=z['normal'];free=z['free_areas'];de=z['dft_energy'];ds=z['dft_strength']
    with np.load(root/metal/'atomic-quadrupole.npz') as z:
        qe=z['energy_hartree'];qv=z['quadrupole_vertices'];static=float(z['beta_static'].real)
    labels=json.loads((args.publication/'pyridine/reference.json').read_text())['wilson']
    shifts=1e7/waves[0]-1e7/waves[1:]
    raw=yaml.safe_load((root/'optical_constants'/f'{metal}-Johnson.yml').read_text())
    constants=np.array([[float(v) for v in line.split()] for line in raw['DATA'][0]['data'].splitlines() if line.strip()]);constants[:,0]*=1000
    experiment=json.loads(args.experiment.read_text())
    def bands(fields):
        area=sers_stokes_lines(shifts,tensors,laser_nm=float(waves[0]),excitation=fields[0]@normal,
              reciprocal=np.einsum('wij,j->wi',fields[1:],normal),temperature_k=298.).complex_tensor
        return area,area/free,100*area/area[0]
    target_area,target_ef,target_ratio=bands(reference_fields)
    # These are experimental Ag-electrode area ratios, not Au measurements or
    # calibrated absolute enhancements. They are reported separately from fitting.
    target_exp=np.array([next(x['area_rel'] for x in experiment['estimates'] if x['Wilson']==b) for b in labels])
    constrained=np.arange(8) if args.constraints=='regional' else np.array([0,1,2,3,7])
    plan=dict(metal=metal,parameters=['tau','area'],baseline_material=original,
       factor_bounds=dict(tau=[.25,args.tau_upper_factor],area=[.5,2.]),quadrupoles=True,fit_grid=251,verification_grid=1001,
       fixed=['geometry','molecular Raman tensors','DFT poles','optical constants','atomic quadrupole susceptibility','all other material parameters'],
       target='DFT local fields, four enhancements and three normalized band ratios',
       constraints_mode=args.constraints,constrained_metric_indices=constrained.tolist(),
       metric_names=['Gaussian-reference spectrum error','Lorentzian-reference spectrum error','Re(alpha)','Im(alpha)',
                    'integrated strength 1-3 eV','integrated strength 3-4.2 eV','integrated strength 4.2-6 eV','integrated strength 1-6 eV','passive response'],
       experiment='Independent comparison for Ag only; aqueous electrode, -0.3 V, digitized relative areas, no absolute EF',
       source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/metal/'refit/observations.npz',root/metal/'atomic-quadrupole.npz',args.experiment]})
    if (out/'definition.json').exists() and json.loads((out/'definition.json').read_text())!=plan:raise ValueError('Saved fit has a different frozen definition')
    write(out/'definition.json',plan)
    cache={}
    for saved in (out/'evaluations').glob('*.json'):
        record=json.loads(saved.read_text())
        if record['grid_points']==251:
            cache[(251,*np.round(record['log_factors'],11))]=(record,None)
    if args.reuse is not None:
        prior=json.loads((args.reuse/'definition.json').read_text())
        if prior['source_hashes']!=plan['source_hashes'] or prior['baseline_material']!=original:
            raise ValueError('Imported evaluations belong to different response inputs')
        for saved in (args.reuse/'evaluations').glob('*.json'):
            record=json.loads(saved.read_text())
            if record['grid_points']==251:
                cache[(251,*np.round(record['log_factors'],11))]=(record,None)
    def evaluate(x,points=251):
        x=np.asarray(x);key=(points,*np.round(x,11))
        if key in cache:return cache[key]
        material=dict(original,tau=float(original['tau']*np.exp(x[0])),area=float(original['area']*np.exp(x[1])))
        grid=np.linspace(1.,6.,points);wave=np.r_[HARTREE_NM*HARTREE_EV/grid,waves]
        z=HARTREE_NM/wave+1j*.0037
        beta=(1/(qe[None,:]-z[:,None])+1/(qe[None,:]+z[:,None]))@np.mean(qv*qv,axis=0)
        before=time.monotonic()
        response=omega_fqfmu_quadrupole_fields(wave,atoms_bohr=xyz,probe_bohr=probe,material=material,
            optical_constants=constants,quadrupole_polarizability=beta,quadrupole_static=static,return_response=True)
        alpha=np.trace(response.total_dipole,axis1=-2,axis2=-1)/3
        dfalpha=(1/(de[None,:]-z[:,None])+1/(de[None,:]+z[:,None]))@ds
        strength=2*de*ds
        gaussian=np.exp(-.5*((grid[:,None]-de[None,:]*HARTREE_EV)/.1)**2)@strength/(.1*np.sqrt(2*np.pi))
        spectrum=2*grid/(np.pi*HARTREE_EV**2)*alpha[:points].imag
        lorentzian=2*grid/(np.pi*HARTREE_EV**2)*dfalpha[:points].imag
        spectral_errors=[np.linalg.norm(spectrum-v)/np.linalg.norm(v) for v in [gaussian,lorentzian]]
        av=alpha[points];dv=dfalpha[points]
        metrics=[*spectral_errors,abs(av.real-dv.real)/abs(dv.real),abs(av.imag-dv.imag)/abs(dv.imag)]
        for lo,hi in [(1.,3.),(3.,4.2),(4.2,6.),(1.,6.)]:
            mask=(grid>=lo)&(grid<=hi)
            reference=np.trapezoid(gaussian[mask],grid[mask])
            metrics.append(abs(np.trapezoid(spectrum[mask],grid[mask])-reference)/max(abs(reference),1e-12))
        fields=response.fields[points:];area,ef,ratio=bands(fields)
        field_error=np.linalg.norm(fields-reference_fields)/np.linalg.norm(reference_fields)
        objective=float(np.mean(((ef-target_ef)/target_ef)**2)+np.mean(((ratio[1:]-target_ratio[1:])/target_ratio[1:])**2)+field_error**2)
        minimum_passive=float(np.linalg.eigvalsh((response.total_dipole.imag+response.total_dipole.imag.swapaxes(-1,-2))*.5).min())
        identifier=hashlib.sha256(np.asarray(key).tobytes()).hexdigest()[:16]
        report=dict(id=identifier,log_factors=x.tolist(),material=material,metrics=list(map(float,metrics)),objective=objective,
            alpha_514=[float(av.real),float(av.imag)],target_alpha_514=[float(dv.real),float(dv.imag)],
            areas=area.tolist(),enhancements=ef.tolist(),relative_areas=ratio.tolist(),minimum_passive_eigenvalue=minimum_passive,
            field_relative_error=float(field_error),grid_points=points,seconds=time.monotonic()-before)
        if metal=='Ag':report['experimental_relative_rms_points']=float(np.sqrt(np.mean((ratio[1:]-target_exp[1:])**2)))
        cache[key]=(report,dict(grid_ev=grid,spectrum=spectrum,dft_gaussian=gaussian,dft_lorentzian=lorentzian,
            fields=fields,alpha=alpha[:points],dft_alpha=dfalpha[:points],target_fields=reference_fields))
        (out/'evaluations').mkdir(exist_ok=True)
        write(out/'evaluations'/(identifier+'.json'),report)
        print(metal,'EVAL',identifier,'factors',np.exp(x),'objective',round(objective,6),'EF1',round(float(ef[0]),5),flush=True)
        return cache[key]
    baseline,_=evaluate([0.,0.]);limits=np.array(baseline['metrics']);scale=np.maximum(limits,.03)
    def margins(x):
        report,_=evaluate(x)
        return np.r_[((limits+1e-8-np.array(report['metrics']))/scale)[constrained],(report['minimum_passive_eigenvalue']+1e-9)/100]
    bounds=[(np.log(.25),np.log(args.tau_upper_factor)),(np.log(.5),np.log(2.))]
    starts=[np.zeros(2)]
    for tf,af in [(1.,.8),(1.,1.25),(.5,1.),(2.,1.),(.5,1.25),(2.,1.25),
                 *[(t,a) for t in (1.2,1.5,2.,3.,4.) for a in (.7,.85,.95,1.)],
                 *[(t,a) for t in (8.,16.) if t<=args.tau_upper_factor for a in (.57,.7,1.)]]:
        if tf>args.tau_upper_factor:continue
        x=np.log([tf,af]);evaluate(x)
        if margins(x).min()>=-1e-8:starts.append(x)
    starts+= [np.asarray(v[0]['log_factors']) for v in cache.values()
              if v[0]['grid_points']==251 and np.all(np.asarray(v[0]['metrics'])[constrained]<=limits[constrained]+1e-8)
              and v[0]['minimum_passive_eigenvalue']>=-1e-9]
    starts=list({tuple(np.round(x,7)):x for x in starts if margins(x).min()>=-1e-8}.values()) or [np.zeros(2)]
    starts=sorted(starts,key=lambda x:evaluate(x)[0]['objective'])[:2]
    optimizers=[]
    for x in starts:
        solution=minimize(lambda v:evaluate(v)[0]['objective'],x,method='SLSQP',bounds=bounds,
            constraints=[dict(type='ineq',fun=margins)],options=dict(ftol=1e-10,maxiter=70,eps=1e-5))
        optimizers.append(dict(success=bool(solution.success),message=solution.message,log_factors=solution.x.tolist()))
    feasible=[z[0] for k,z in cache.items() if k[0]==251 and np.all(np.array(z[0]['metrics'])[constrained]<=limits[constrained]+2e-8) and z[0]['minimum_passive_eigenvalue']>=-1e-9]
    baseline_fine,baseline_arrays=evaluate([0.,0.],1001)
    fine=[]
    for candidate in sorted(feasible,key=lambda r:r['objective'])[:4]:
        record,arrays=evaluate(candidate['log_factors'],1001)
        if np.all(np.array(record['metrics'])[constrained]<=np.array(baseline_fine['metrics'])[constrained]+2e-8) and record['minimum_passive_eigenvalue']>=-1e-9:fine.append((record,arrays))
    fine_limits=np.asarray(baseline_fine['metrics']);fine_scale=np.maximum(fine_limits,.03)
    def fine_margins(x):
        report,_=evaluate(x,1001)
        return np.r_[((fine_limits+1e-8-np.asarray(report['metrics']))/fine_scale)[constrained],
                     (report['minimum_passive_eigenvalue']+1e-9)/100]
    for candidate in sorted(feasible,key=lambda r:r['objective'])[:2]:
        fit=minimize(lambda x:evaluate(x,1001)[0]['objective'],candidate['log_factors'],
            method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=fine_margins)],
            options=dict(ftol=1e-10,maxiter=45,eps=1e-5))
        optimizers.append(dict(grid_points=1001,success=bool(fit.success),message=fit.message,log_factors=fit.x.tolist()))
    for record,arrays in cache.values():
        if record['grid_points']==1001 and np.all(np.asarray(record['metrics'])[constrained]<=fine_limits[constrained]+2e-8) and record['minimum_passive_eigenvalue']>=-1e-9:
            fine.append((record,arrays))
    if not fine:
        write(out/'result.json',dict(passed=False,baseline=baseline_fine,best=None,optimizers=optimizers,
             reason='No passive candidate satisfies every non-deterioration constraint on the fine grid',
             labels=labels,seconds=time.monotonic()-start))
        print(metal,'NO_QUALIFIED_CANDIDATE',flush=True)
        return
    best,arrays=min(fine,key=lambda v:v[0]['objective'])
    np.savez(out/'baseline.npz',**baseline_arrays);np.savez(out/'candidate.npz',**arrays)
    result=dict(passed=True,baseline=baseline_fine,best=best,optimizers=optimizers,evaluations=len(cache),
       constraints_mode=args.constraints,constrained_metric_indices=constrained.tolist(),
       tau_upper_factor=args.tau_upper_factor,
       labels=labels,DFT=dict(areas=target_area.tolist(),enhancements=target_ef.tolist(),relative_areas=target_ratio.tolist()),
       experiment=experiment if metal=='Ag' else None,strict_nonworsening_verified=True,
       improved=best['objective']<baseline_fine['objective']-1e-8,seconds=time.monotonic()-start)
    write(out/'result.json',result)
    print(metal,'FINAL',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('metal',choices=('Ag','Au'))
    for key in ('fields','publication','experiment','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--constraints',choices=['global','regional'],default='global')
    p.add_argument('--reuse',type=Path,help='Reuse compatible saved coarse response evaluations')
    p.add_argument('--tau-upper-factor',type=float,default=4.)
    main(p.parse_args())
