"""Finish a finite, already launched numerical campaign and planar SE fit.

No acquisition/refinement callback exists. Numerical control failures are
reported explicitly; they never trigger more electronic points or relax bounds.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,os,subprocess,sys,time,traceback,shutil
ROOT=Path(os.environ['FAM_CAMPAIGN_ROOT']);BASE=ROOT/'DVR_three_H';OUT=BASE/'adiabatic_3D'


def state(stage,**kw):
    row=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),new_QM_jobs=0,**kw)
    target=OUT/'campaign_status.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2)+'\n');tmp.replace(target)
    print(json.dumps(row),flush=True)


def execute(script,env):
    subprocess.run([sys.executable,'-c',f'import runpy; import fit_three_hydrogen_surface; runpy.run_path({script!r},run_name="__main__")'],cwd=ROOT,env=env,check=True)


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical work only')
    env=os.environ.copy();env.update(FAM_RUNTIME_OVERLAY=str(ROOT/'runtime_adiabatic_3D_20261025_v5'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')
    deadline=time.monotonic()+7200;prior=None
    while True:
        stages={}
        for label in ('parent','13C','15N','D_syn','D_anti'):
            for case in ('Sbig_k2','Sbig_k3','Sbig_k4','Ssmall_k2','Ssmall_k3','Ssmall_k4'):
                path=OUT/'isotopes'/label/case/'status.json'
                row=json.loads(path.read_text()) if path.exists() else dict(stage='pending')
                stages[f'{label}/{case}']=row['stage']
        if any(v=='failed' for v in stages.values()):raise ValueError(f'Failed isotope DVR: {stages}')
        done=sum(v=='diagnostic_complete' for v in stages.values())
        if done!=prior:state('isotope_DVR',completed=done,total=30);prior=done
        if done==30:break
        if time.monotonic()>deadline:raise TimeoutError('Finite isotope campaign exceeded its completion deadline')
        time.sleep(20)
    state('assembling_matched_hybrid')
    env.update(FAM_ASSEMBLY_ROOT='adiabatic_3D/isotopes',FAM_ASSEMBLY_ADIABATIC='1',FAM_ASSEMBLY_RICHARDSON_ORDER='4')
    execute('assemble_mapped_isotope_hybrid.py',env)
    assembly=json.loads((OUT/'isotopes/hybrid_assembly.json').read_text())
    observed_control=max(max(r[k] for k in ('maximum_mesh_extrapolation_change_MHz',
        'maximum_domain_change_MHz','maximum_state80_to120_change_MHz')) for r in assembly['rows'].values())
    state('fitting_planar_equilibrium',free_native_coordinates=9,fit_controls=4,
        numerical_controls_passed=assembly['numerical_controls_passed'],observed_control_maximum_MHz=observed_control)
    execute('audit_three_hydrogen_parity.py',env)
    env.update(FAM_TENSOR_ROOT='DVR_three_H/adiabatic_3D/isotopes/hybrid_tensors',FAM_TENSOR_DIMENSION='3D',
        FAM_FIT_TAG='DVR3D_VAD_planar',FAM_REFERENCE_RESULT='full_geometry_refinement_fits/BO_refined_variable/fixed_hyperfine/result.json',
        FIT_SEED='planar',GEOMETRY_VARIANT='fully_planar',ALL_GEOMETRY_PREDICATES='1',FAM_MAX_NFEV='250')
    specifications=[('DVR3D_VAD_planar',.002,.3,1)]
    specifications += [(f'DVR3D_VAD_planar_relaxed_w{w}',.003,.5,w) for w in (1,10,100)]
    workers=[]
    for tag,bond,angle,weight in specifications:
        current=env.copy();current.update(FAM_FIT_TAG=tag,FAM_BOND_PREDICATE_SIGMA_A=str(bond),
            FAM_ANGLE_PREDICATE_SIGMA_DEG=str(angle),FAM_MAX_BOND_CHANGE_A=str(bond),
            FAM_MAX_ANGLE_CHANGE_DEG=str(angle),FAM_SYSTEM_WEIGHT_MULTIPLIERS=json.dumps(dict(parent=weight)))
        logpath=OUT/f'{tag}_worker.log'
        with logpath.open('w') as log:
            process=subprocess.Popen([sys.executable,'-c','import runpy; import fit_three_hydrogen_surface; runpy.run_path("refit_full_geometry_predicates.py",run_name="__main__")'],
                cwd=ROOT,env=current,stdout=log,stderr=subprocess.STDOUT)
        workers.append((tag,process))
    for tag,process in workers:
        if process.wait()!=0:raise RuntimeError(f'Planar fit control failed: {tag}')
    tags=['DVR2D_VAD_planar_control','DVR3D_VAD_planar_coarse']
    tags += [f'DVR3D_VAD_planar_relaxed_w{w}_coarse' for w in (1,10,100)]
    tags += [specification[0] for specification in specifications]
    env['FAM_REPORT_FIT_TAGS']=','.join(tags)
    execute('report_three_hydrogen_se.py',env)
    for tag in env['FAM_REPORT_FIT_TAGS'].split(','):
        source=ROOT/'full_geometry_refinement_fits'/tag
        shutil.copytree(source,OUT/'SE_fits'/tag,dirs_exist_ok=True)
    report=json.loads((OUT/'SE_comparison.json').read_text());fit=report['fits']['DVR3D_VAD_planar_relaxed_w100']
    if not fit['success']:raise ValueError('Planar spectral fit did not converge')
    state('complete',scope='Finite fixed-bath adiabatic 3D isotope campaign and exactly planar equilibrium fit; achieved numerical controls and original 10 kHz gate reported without changing the gate',
        numerical_controls_passed=assembly['numerical_controls_passed'],observed_control_maximum_MHz=observed_control,
        RMS_MHz=fit['RMS_all_lines_MHz'],parent_RMS_MHz=fit['parent_RMS_MHz'],
        maximum_planarity_error_A=fit['maximum_distance_from_heavy_atom_plane_A'],free_native_coordinates=9,
        reported_priority_fit='DVR3D_VAD_planar_relaxed_w100',parent_objective_weight_multiplier=100,
        physical_SE_uncertainties_assigned=False)


if __name__=='__main__':
    try:main()
    except Exception as error:
        state('failed',error=str(error),traceback=traceback.format_exc());raise
