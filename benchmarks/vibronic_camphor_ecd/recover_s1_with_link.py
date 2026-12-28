"""Resume camphor S1 with the existing LINK optimizer and APOC AO tracking.

The failed Gaussian checkpoint supplies geometry and the SCF seed. Each
Gaussian call is a derivative point; LINK owns the geometry iterations and
APOC owns the accepted electronic-state history. No native Opt is launched.
"""
from pathlib import Path
import argparse,json,os,socket
import numpy as np
from matrix_gaussian.fchk import _read_fchk_blocks,lower_to_symmetric
from matrix_smith import write_gicforge_build_sections
from matrix_link.optimizer import coordinate_model_from_xyzin,optimizer_hessian_from_cartesian,OptimizerSettings,optimize_geometry,optimizer_result_to_json
from matrix_link.scan import QMScanBackend,_gaussian_route


def recover_completed_initial_point(folder, xyzin, model, backend, settings):
    """Restore an electronically completed point after an importer failure.

    Use the normal LINK cache and APOC assignment, with the lossless derivative
    artifact as the energy/gradient source. This performs no electronic job.
    """
    from dataclasses import replace
    import hashlib
    from matrix_gaussian import read_gaussian_point_result
    from matrix_gaussian.electronic import gaussian_state_reference_energy_hartree
    from matrix_gaussian.td_tracking import write_td_ao_fingerprints, REPRESENTATION
    from matrix_link.optimizer import GeometryEvaluationService, OptimizerEvaluation
    from matrix_link.scan import PointEvaluationResult, write_point_result

    cache = folder / 'optimizer_cache.jsonl'
    point = folder / 'backend_points/eval_00000/point_0000'
    if not (point / 'matrix_derivatives.json').is_file():
        return
    if cache.exists() and cache.read_text().strip():
        return
    parsed = read_gaussian_point_result(point / 'gauin.log', require_gradient=True)
    if not parsed.normal_termination:
        raise RuntimeError('Initial electronic point did not terminate normally')
    derivatives = json.loads((point / 'matrix_derivatives.json').read_text())
    if derivatives['schema'] != 'matrix.link.full_precision_derivatives.v1':
        raise RuntimeError('Unrecognized derivative transport contract')
    service = GeometryEvaluationService(xyzin_path=xyzin, run_dir=folder,
        coordinate_model=model, backend=backend, settings=settings)
    coordinates = np.asarray(derivatives['coordinates_angstrom'])
    if not np.allclose(coordinates, service.reference_coordinates, atol=2e-10, rtol=0):
        raise RuntimeError('Completed point is not the initial LINK geometry')
    archive = write_td_ao_fingerprints(point/'gauin.log', point/'gauin.fchk',
                                     point/'gaussian_state_fingerprints.npz')
    with np.load(archive, allow_pickle=False) as data:
        state_ids = data['state_ids'].astype(int).tolist()
        excitation = data['excitation_energies_hartree'].tolist()
    execution = dict(state_fingerprint_file=str(archive),
        state_fingerprint_representation=REPRESENTATION,
        ground_energy_hartree=gaussian_state_reference_energy_hartree(point/'gauin.log'),
        state_ids=state_ids, excitation_energies_hartree=excitation,
        gradient_electronic_state=1, restart_artifact=str(point/'gauin.chk'),
        _requested_properties=['energy', 'gradient'], link_evaluation_tag='initial',
        energy_evaluations=1, gradient_evaluations=1, hessian_evaluations=0,
        derivative_transport='completed_gaussian_lossless_checkpoint_artifact',
        recovery_source_sha256={name: hashlib.sha256((point/name).read_bytes()).hexdigest()
            for name in ('gauin.gjf','gauin.log','matrix_derivatives.json')})
    result = PointEvaluationResult(point_index=0, displacement=0.,
        energy_hartree=derivatives['energy_hartree'],
        gradient_hartree_per_bohr=np.asarray(derivatives['gradient_hartree_per_bohr']),
        backend_coordinates_angstrom=coordinates, execution=execution,
        source='Recovered normal-termination GDV initial Force point')
    result = service._follow_electronic_state(result)
    if result.execution['selected_electronic_state'] != 1:
        raise RuntimeError('Recovered gradient does not belong to the selected state')
    result = replace(result, energy_hartree=derivatives['energy_hartree'])
    service.cache.add(OptimizerEvaluation(q=np.zeros(len(model.labels)),
        coordinates_angstrom=coordinates, result=result))
    service.cache.flush()
    write_point_result(folder/'points/eval_00000.json', result)
    write_point_result(folder/'recovered_initial_point.json', result)
    print('Recovered completed initial Force point into LINK/APOC cache', flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--prepare-only',action='store_true');a=p.parse_args();root=a.root.resolve()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    proposal=json.loads((root/'link-recovery/proposal.json').read_text())
    failed=root/'S1_opt_freq/S1_opt_freq.fchk';ground=root/'S1_properties_at_S0/S1_properties_at_S0.fchk'
    if not ground.exists():ground=root/'S0_opt_freq/S0_opt_freq.fchk'
    s1=_read_fchk_blocks(failed);s0=_read_fchk_blocks(ground)
    x=np.asarray(s1['Current cartesian coordinates']).reshape(-1,3)*.529177210903
    y=np.asarray(s0['Current cartesian coordinates']).reshape(-1,3)*.529177210903
    symbols=[line.split()[0] for line in (root/'inputs/camphor_SS.xyz').read_text().splitlines()[2:]]
    folder=root/'LINK_S1';folder.mkdir(exist_ok=True);xyzin=folder/'seed.xyzin'
    if not xyzin.exists() or '#ORACLE_SONIC_CONTRACT' not in xyzin.read_text():
        from matrix_oracle import analyze_structure,write_oracle_sonic_contract_from_xyzin
        from matrix_fragments import write_fragment_build_section
        source=folder/'seed.xyz'
        source.write_text(str(len(x))+'\nCamphor S1 checkpoint recovery: LINK/APOC\n'+'\n'.join(f'{s} {v[0]:.12f} {v[1]:.12f} {v[2]:.12f}' for s,v in zip(symbols,x))+'\n')
        analyze_structure(source,xyzin,source_kind='xyz',cartesian_symmetrization='inspect')
        write_fragment_build_section(xyzin)
        write_oracle_sonic_contract_from_xyzin(xyzin)
    definition=write_gicforge_build_sections(xyzin,symmetrize=True)
    model=coordinate_model_from_xyzin(xyzin,kind='sonic',task_regime='MINIMUM',retained_group='C1',sonic_definition=definition)
    mass=np.asarray(s0['Real atomic weights'])[:len(x)];xc=x-np.average(x,axis=0,weights=mass);yc=y-np.average(y,axis=0,weights=mass)
    u,_,vt=np.linalg.svd((yc*mass[:,None]).T@xc);rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt;Q=np.kron(np.eye(len(x)),rotation.T)
    initial=optimizer_hessian_from_cartesian(Q@lower_to_symmetric(s0['Cartesian Force Constants'])@Q.T,model,coordinates_angstrom=x,cartesian_gradient_hartree_per_bohr=np.zeros(3*len(x)))
    gdv=Path('/home/enzo/gaussian_versions/gdv.j32/gdv');paths=':'.join(str(gdv/v) for v in ('bsd','local','extras','.'))
    env=dict(GAUSS_EXEDIR=paths,GAUSS_SCRDIR=str(folder/'scratch'),GDVBASIS=str(gdv/'basis'),LD_LIBRARY_PATH=paths+':'+os.environ.get('LD_LIBRARY_PATH',''),PATH=paths+':'+os.environ['PATH']);(folder/'scratch').mkdir(exist_ok=True)
    backend=QMScanBackend(name='gdv',route='#p B3LYP/def2TZVP EmpiricalDispersion=GD3BJ TD=(Singlets,Root=1)',charge=0,multiplicity=1,executable=str(gdv/'gdv'),env=env,processors=32,memory_gb=128,electronic_state=1,excited_states=6,state_tracking='apoc',state_tracking_initial_roots=6,state_tracking_max_roots=12,gaussian_native_checkpoint_restart=True,restart_artifact=root/'S1_opt_freq/S1_opt_freq.chk')
    settings=OptimizerSettings(max_steps=50,compute_final_hessian=True,require_exact_final_hessian=True,resume=(folder/'optimizer_cache.jsonl').exists())
    preview=dict(host=socket.getfqdn(),owner='matrix_link.optimizer.optimize_geometry',electronic_state_owner='APOC cross-geometry AO transition-density overlap',coordinate_model='automatic SONIC/ESALC-I with standard SOOP out-of-plane block, C1',seed_checkpoint=str(failed),initial_hessian=f'rotated completed Hessian from {ground}; approximate optimizer preconditioner only',gradient_route=_gaussian_route(backend)+' Guess=Read Force',final_hessian_route=_gaussian_route(backend)+' Guess=Read Freq=Analytic',root_spaces=[6,8,10,12],root_policy='APOC-selected electronic character; recompute derivative for the selected energetic root',maximum_optimizer_steps=settings.max_steps,threads_per_job=32,memory_GB_per_job=128)
    (folder/'prepared-plan.json').write_text(json.dumps(preview,indent=2)+'\n');print(json.dumps(preview,indent=2),flush=True)
    from matrix_gaussian import write_gaussian_point_input
    for label,key in (('force-preview','gradient_route'),('hessian-preview','final_hessian_route')):
        write_gaussian_point_input(root/'link-recovery'/(label+'.gjf'),tuple(symbols),x,route=preview[key],title='Approved-model LINK/APOC recovery proposal',charge=0,multiplicity=1,link0=('%Mem=128GB','%NProcShared=32','%Chk=gauin.chk','%OldChk='+str(root/'S1_opt_freq/S1_opt_freq.chk')),ensure_force=(label=='force-preview'))
    if a.prepare_only:return
    if proposal['status']!='approved':raise RuntimeError('Exact generated LINK/GDV routes require explicit user approval')
    from matrix_core.calculation_launch import CalculationResources,build_calculation_launch_plan,authorize_calculation_launch,write_calculation_authorization_bundle,CALCULATION_AUTHORIZATION_BUNDLE_ENV
    import sys
    plan=build_calculation_launch_plan(backend='LINK/APOC/GDV camphor S1 recovery',input_path=root/'link-recovery/proposal.json',command=[sys.executable,str(Path(__file__).resolve()),str(root)],resources=CalculationResources(1,32,128.),workdir=folder,host='oracle.sns.it')
    auth=authorize_calculation_launch(plan,approved_plan_sha256=plan.sha256,authorized_by=proposal['authorization'])
    bundle=write_calculation_authorization_bundle(folder/'parent-authorization.json',plan,auth);os.environ[CALCULATION_AUTHORIZATION_BUNDLE_ENV]=str(bundle)
    recover_completed_initial_point(folder,xyzin,model,backend,settings)
    result=optimize_geometry(xyzin,run_dir=folder,coordinate_model=model,backend=backend,settings=settings,initial_hessian=initial,initial_hessian_source=f'completed {ground} as approximate S1 preconditioner',allow_native_sycart=False)
    (folder/'result.json').write_text(json.dumps(optimizer_result_to_json(result),indent=2)+'\n')
    print('LINK optimization completed; converged=',result.converged,flush=True)

if __name__=='__main__':main()
