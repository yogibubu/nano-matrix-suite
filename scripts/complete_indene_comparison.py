"""Larger-molecule application of existing curvilinear reduced-field owners.

The archived complete B3LYP GVPT2 job is an independent reference. New jobs
acquire only diagonal E/G information for the inexpensive coupled model.
No eigensolver, selection or dressing algorithm is defined here.
"""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from full_metric_benchmark_common import require_compute_host
from complete_methanol_comparison import prepare_molecular_reference,save,sha,BOHR

ROOT=Path('docs/science/indene_reduced_20261123/oracle/ch_local')
SOURCE=Path.home()/'indene'
FCHK=SOURCE/'indene_hpcs2.fchk'


def prepare():
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_chem import preprocess_to_enriched_xyz,write_validation_section
    from matrix_chem.topology.elements import atomic_symbol
    from matrix_fragments import write_fragment_build_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    from matrix_smith.internal_analysis import build_internal_analysis_from_oracle
    from matrix_smith.definition import gic_definition_section_lines
    from matrix_core import replace_section
    require_compute_host();ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/'indene.xyzin'
    if not path.exists():
        f=read_gaussian_fchk(FCHK)
        symbols=[atomic_symbol(int(z)) for z in f.atomic_numbers]
        xyz=f.cartesian_coordinates_bohr.reshape(-1,3)*BOHR
        source=ROOT/'indene.xyz'
        source.write_text(str(len(xyz))+'\nArchived B3LYP GVPT2 reference geometry\n'+
            '\n'.join(a+' '+' '.join(f'{v:.14f}' for v in x) for a,x in zip(symbols,xyz))+'\n')
        preprocess_to_enriched_xyz(source,path,cartesian_symmetrization='retain')
        write_fragment_build_section(path);write_validation_section(path)
        write_oracle_sonic_contract_from_xyzin(path)
        analysis=build_internal_analysis_from_oracle(path,symmetry_group='C1')
        replace_section(path,'GIC',gic_definition_section_lines(analysis))
    result=prepare_molecular_reference(ROOT,FCHK,path,periodic=False,
        source_level='B3LYP/6-31G(d)',molecule='Indene',local_bond_policy='terminal')
    print('INDENE_REFERENCE',json.dumps(result[-1]),flush=True)
    return result


def acquire():
    from matrix_smith import build_primitive_b_matrix
    from complete_formamide_comparison import run_formamide_gradient_points
    raw,definition,chart,cfg,mapping,identity=prepare()
    n=len(mapping);nbonds=len(identity['local_bonds'])
    cfg.update(electronic_route='B3LYP/6-31G(d)',basis_section='',maximum_concurrent_jobs=4)
    pb=np.asarray(build_primitive_b_matrix(definition,coordinates_angstrom=cfg['reference_A']).rows)
    bonds=[k for k,p in enumerate(definition.primitives) if p.function=='R' and list(p.atoms) in identity['local_bonds']]
    tangent=np.linalg.solve(np.vstack((chart.frozen_b_per_angstrom,chart.rigid_constraint_rows)),
        np.vstack((mapping,np.zeros((6,n)))))
    points=[]
    for i in range(n):
        step=.01/abs((pb[bonds[i]]@tangent)[i]) if i<nbonds else .1
        for multiple in (-2,-1,1,2):
            q=np.zeros(n);q[i]=multiple*step
            points.append(dict(id=f'diag{i:02d}_{multiple:+d}',mixed_q=q.tolist(),
                geometry_A=chart.geometry_at_displacement_angstrom(mapping@q).tolist(),role='diagonal_gradient'))
    plan=dict(schema='matrix.indene.diagonal_eg_acquisition.v1',reference=identity,
        source_full_GVPT2=str(SOURCE/'indene_hpcs2.out'),source_sha256=sha(SOURCE/'indene_hpcs2.out'),
        points=points,new_gradient_jobs=len(points),maximum_concurrent_jobs=4,
        threads_per_job=8,memory_GB_per_job=64,source_Hessian_reused=True,displaced_Hessians=0,
        diagonal_stretches='analytic one-dimensional VPT2 only',
        reference_directions=f'{nbonds} individual bond distances and {n-nbonds} normal curvilinear coordinates',
        role='inexpensive harmonically coupled anharmonic baseline; no mixed anharmonic electronic acquisition',
        experimental_data_used=False)
    digest=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest();plan['sha256']=digest
    path=ROOT/'diagonal_acquisition_plan.json'
    if path.exists() and json.loads(path.read_text())['sha256']!=digest:raise ValueError('Frozen indene acquisition changed')
    save(path,plan);print('INDENE_PLAN',len(points),digest,flush=True)
    # Reuse observations only when the physical geometry is identical.
    # Native gradients are covectors: g_new = g_old (dq_old/dq_new).
    oldroot=ROOT.parent
    oldpath=oldroot/'diagonal_acquired.json'
    reused=[]
    if oldpath.exists():
        archived=json.loads(oldpath.read_text())['results']
        oldmap=np.load(oldroot/'mixed_gf.npz')['mapping']
        transport=np.linalg.solve(oldmap,mapping)
        for point in points:
            directory=ROOT/point['id'];result=directory/'result.json'
            if result.exists():continue
            matches=[r for r in archived if np.max(abs(np.array(r['geometry_A'])-point['geometry_A']))<1e-9]
            if not matches:continue
            source=matches[0];directory.mkdir(exist_ok=True)
            value=dict(source,**point,plan_sha256=digest,
                gradient_hartree_per_mixed_q=(np.array(source['gradient_hartree_per_mixed_q'])@transport).tolist(),
                reused_source=str(oldroot/source['id']),new_electronic_job=False)
            save(result,value)
            for name in ('output.log','state.fchk'):
                target=directory/name
                if not target.exists():target.symlink_to((oldroot/source['id']/name).resolve())
            reused.append(point['id'])
    print('INDENE_EXACT_OBSERVATIONS_REUSED',len(reused),flush=True)
    tick=time.perf_counter()
    results=run_formamide_gradient_points(ROOT,points,cfg,chart,definition,mapping,ROOT,digest)
    save(ROOT/'diagonal_acquired.json',dict(plan_sha256=digest,results=results,
        invocation_wall_seconds=time.perf_counter()-tick))
    print('INDENE_ACQUISITION_COMPLETE',len(results),flush=True)


def fit():
    from matrix_architect.acquisition import _finite_difference_derivative_weights
    from complete_formamide_comparison import recorded_electronic_costs
    require_compute_host();rows=json.loads((ROOT/'diagonal_acquired.json').read_text())['results']
    data=np.load(ROOT/'mixed_gf.npz');out=[]
    for i in range(len(data['mapping'])):
        r=[x for x in rows if x['id'].startswith(f'diag{i:02d}_')]
        q=np.array([x['mixed_q'][i] for x in r]);g=np.array([x['gradient_hartree_per_mixed_q'][i] for x in r])
        d=_finite_difference_derivative_weights(q,maximum_derivative=3)@g
        out.append(dict(index=i,f3_hartree=float(d[2]),f4_hartree=float(d[3]),
            gradient_curvature_hartree=float(d[1]),harmonic_curvature_hartree=float(data['f2'][i,i]),
            source_points=[x['id'] for x in r]))
    save(ROOT/'SAM_diagonal_derivatives.json',out)
    save(ROOT/'diagonal_acquisition_cost.json',recorded_electronic_costs([ROOT/x['id']/'output.log' for x in rows]))
    print('INDENE_DIAGONALS',len(out),flush=True)


def report():
    """Audit saved target solutions; no Hamiltonian or external sums rebuilt."""
    import csv
    from itertools import combinations
    from matrix_pdvci.recycled_roots import embedded_root_overlaps
    require_compute_host()
    base=ROOT/'harmonically_coupled_full_kinetic'/'target_windows_Q3_reference_ground'
    source=json.loads((ROOT/'full_gvpt2_reference.json').read_text())
    rows=[]
    for mode,old in enumerate(source['rows'],1):
        controls=[]
        for width in (200,400,800,1200,1600,2400,4500):
            paths=[base.with_name(base.name+'_membership0.1_targeted_guarded')/f'W{width}'/f'mode{mode:02d}'/'mixed_refinement.json',
                   base.with_name(base.name+'_membership0.1_targeted')/f'W{width}'/f'mode{mode:02d}'/'mixed_refinement.json',
                   base.with_name(base.name+'_membership0.1')/f'W{width}'/f'mode{mode:02d}'/'mixed_refinement.json',
                   base/f'W{width}'/f'mode{mode:02d}'/'mixed_refinement.json']
            path=next((p for p in paths if p.exists()),None)
            if path is None:continue
            try:record=json.loads(path.read_text())
            except json.JSONDecodeError:continue  # A running owner is writing its checkpoint.
            if not (record['selected_converged'] or record['declared_selection_domain_exhausted']):continue
            last=record['history'][-1]
            solution=path.with_name('mixed_refinement_solution.npz')
            if not solution.exists():continue
            with np.load(solution) as z:
                roots=z['tracked_roots'];g,e=map(int,roots)
                origin=float(z['energies_cm'][e]-z['energies_cm'][g])
                strength=float(16.194107547*origin*np.sum(abs(z['transition_matrices'][:,0,1])**2))
            if abs(origin-last['origins_cm'][1])>1e-7 or abs(strength-last['intensities_km_mol'][1])>1e-7:
                raise ValueError('Saved target eigenvalues/moments disagree with report')
            controls.append(dict(window_cm=width,origin_cm=origin,intensity_km_mol=strength,
                products=last['products'],character_strength=last['mode_character_strengths'][0],
                character_components=last['character_components'][0],
                selected_converged=record['selected_converged'],
                ground_is_lowest=last.get('ground_is_lowest', False),
                domain_exhausted=record['declared_selection_domain_exhausted'],
                resource_budget_exhausted=record['resource_budget_exhausted'],
                nuclear_seconds=record['nuclear_seconds'],solution=str(solution),
                guarded=record['provenance'].get('window_continuation',False),
                membership_threshold=record['provenance'].get('resonance_membership_threshold'),
                record_sha256=sha(path),solution_sha256=sha(solution)))
        row=dict(mode=mode,gvpt2=old,controls=controls,window_control_passed=False)
        if controls:
            row['final']=controls[-1]
        guard_controls=[c for c in controls if c['guarded']]
        comparable=guard_controls if guard_controls else controls
        if comparable:row['final']=comparable[-1]
        if len(comparable)>=2:
            a,b=comparable[-2:]
            with np.load(a['solution']) as x,np.load(b['solution']) as y:
                overlap=embedded_root_overlaps(x['states'],x['vectors'][:,x['tracked_roots'][1:]],
                    y['states'],y['vectors'][:,y['tracked_roots'][1:]])
            de=abs(a['origin_cm']-b['origin_cm'])
            di=abs(a['intensity_km_mol']-b['intensity_km_mol'])/(1e-5+max(abs(a['intensity_km_mol']),abs(b['intensity_km_mol'])))
            row.update(window_frequency_change_cm=de,window_intensity_relative_change=di,
                window_squared_overlap=float(overlap[0,0]),
                window_control_passed=bool(de<=.2 and di<=.01 and overlap[0,0]>=.5 and all(
                    (c['selected_converged'] or c['domain_exhausted']) and c['ground_is_lowest']
                    and not c['resource_budget_exhausted'] for c in (a,b))))
        rows.append(row)
    frames = {}
    for row in rows:
        if 'final' in row:
            with np.load(row['final']['solution']) as saved:
                frames[row['mode']] = (saved['states'], saved['vectors'][:, saved['tracked_roots'][1:]])
    shared = []
    for left, right in combinations((row for row in rows if row['mode'] in frames), 2):
        a, b = left['final'], right['final']
        separation = abs(a['origin_cm'] - b['origin_cm'])
        old_states, old_vectors = frames[left['mode']]
        new_states, new_vectors = frames[right['mode']]
        overlap = embedded_root_overlaps(old_states, old_vectors, new_states, new_vectors)[0, 0]
        if overlap >= .99:
            shared.append(dict(modes=[left['mode'], right['mode']],
                               squared_overlap=float(overlap), separation_cm=separation))
    shared_modes = {mode for pair in shared for mode in pair['modes']}
    for row in rows:
        row['shares_assigned_line'] = row['mode'] in shared_modes
        row['assignment_accepted'] = row['window_control_passed'] and not row['shares_assigned_line']
    done=[r for r in rows if r['window_control_passed']]
    accepted = [r for r in rows if r['assignment_accepted']]
    out=dict(schema='matrix.indene.saved_comparison.v1',rows=rows,total_modes=len(rows),
        completed_window_controls=len(done),remaining_modes=[r['mode']for r in rows if not r['window_control_passed']],
        shared_assignments=shared,
        distinct_window_stable_assignments=len(accepted),
        unresolved_assignment_modes=[row['mode'] for row in rows if not row['assignment_accepted']],
        coordinate_rule='terminal stretches, torsions and inversions local; other directions normal curvilinear',
        local_stretches=8,normal_complement=37,
        field='diagonal anharmonic potential, every quadratic potential coupling, all acquired geometric kinetic derivatives',
        mixed_anharmonic_potential_acquired=False,external_state_sums=0,
        experimental_data_used=False,full_gvpt2_coordinates='rectilinear normal modes')
    directory=ROOT/'final_comparison';directory.mkdir(exist_ok=True)
    save(directory/'indene_comparison.json',out)
    with (directory/'indene_fundamentals.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(('mode','gvpt2_cm','model_cm','gvpt2_intensity','model_intensity','window_frequency_change_cm','window_intensity_relative_change','assignment_accepted'))
        for r in rows:
            q=r.get('final',{}) if r['assignment_accepted'] else {};writer.writerow((r['mode'],r['gvpt2']['fundamental_cm'],q.get('origin_cm'),
                r['gvpt2']['ir_km_mol'],q.get('intensity_km_mol'),r.get('window_frequency_change_cm'),
                r.get('window_intensity_relative_change'),r['assignment_accepted']))
    print('INDENE_WINDOW_CONTROLS',len(done),'/',len(rows),'remaining',out['remaining_modes'],flush=True)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','acquire','fit','operators','coupled','kinetic-coupled','targets','shared2','shared3','windows200','windows400','windows800','windows1200','catalogue','report','converge'));p.add_argument('--target-modes',nargs='+',type=int);p.add_argument('--complete-kinetic',action='store_true');p.add_argument('--ground-seed-threshold',type=float,default=None);p.add_argument('--membership-threshold',type=float,default=.1);a=p.parse_args()
    if a.stage=='operators':
        from complete_methanol_comparison import prepare_common_operators
        prepare_common_operators(ROOT,ROOT/'indene.xyzin',FCHK)
    elif a.stage=='kinetic-coupled':
        from complete_methanol_comparison import prepare_coupled_model
        prepare_coupled_model(ROOT,output_name='harmonically_coupled_full_kinetic',diagonal_window=1e-8,mixing_threshold=.1,complete_kinetic=True)
    elif a.stage=='coupled':
        from complete_methanol_comparison import prepare_coupled_model
        prepare_coupled_model(ROOT,output_name='harmonically_coupled_selected_polyads',diagonal_window=1e-8,mixing_threshold=.1)
    elif a.stage in ('shared2','shared3'):
        from complete_methanol_comparison import solve_shared_coupled_targets
        solve_shared_coupled_targets(ROOT,maximum_total_quanta=int(a.stage[-1]),model_directory='harmonically_coupled_diagonal_vpt2')
    elif a.stage.startswith('windows'):
        from complete_methanol_comparison import solve_coupled_targets
        solve_coupled_targets(ROOT,window_cm=float(a.stage[7:]),target_modes=None if a.target_modes is None else tuple(k-1 for k in a.target_modes),model_directory='harmonically_coupled_full_kinetic' if a.complete_kinetic else 'harmonically_coupled_selected_polyads',ground_seed_threshold=a.ground_seed_threshold,membership_threshold=a.membership_threshold)
    elif a.stage=='targets':
        from complete_methanol_comparison import solve_coupled_targets
        solve_coupled_targets(ROOT)
    elif a.stage=='converge':
        from complete_methanol_comparison import solve_coupled_targets
        from matrix_pdvci.vp2td_input import load_reference
        require_compute_host()
        model='harmonically_coupled_full_kinetic'
        ref,_=load_reference(ROOT/model/'complete_reference',use_native=False)
        targets=tuple(range(45)) if a.target_modes is None else tuple(k-1 for k in a.target_modes)
        for target in targets:
            for width in (400.,800.,1200.,1600.,2400.,4500.):
                solve_coupled_targets(ROOT,window_cm=width,target_modes=(target,),model_directory=model,
                    membership_threshold=.1,resonance_expansion='targeted',guarded=True,preloaded_reference=ref)
                result=report();row=result['rows'][target]
                if row['window_control_passed']:break
    elif a.stage=='report':report()
    elif a.stage=='catalogue':
        from complete_methanol_comparison import catalogue_essential_couplings
        catalogue_essential_couplings(ROOT,ROOT/'indene.xyzin')
    else:{'prepare':prepare,'acquire':acquire,'fit':fit}[a.stage]()
