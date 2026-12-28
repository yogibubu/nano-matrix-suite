"""Remote orchestration of existing mixed PDVCI and three-LAM projections.

No eigensolver, contact-transformation or selection algorithm is defined here.
The archived field is a same-field control in its original coordinate chart;
it is not a measured primitive-coordinate energy/gradient acquisition.
"""
from pathlib import Path
from itertools import combinations, combinations_with_replacement, product
from collections import Counter
from math import factorial
import json, os, sys, time, hashlib, argparse, re
import numpy as np
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import require_compute_host


def acquire_harmonic_baseline(*, wagging_extension=False, lam_source_control=False):
    """Fixed gradient acquisition using the existing mixed GF and chart owners."""
    from matrix_gf.mixed_reference import build_mixed_gf_reference
    from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    host=require_compute_host();cm=219474.6313705;.529177210903
    root=Path('docs/science/formamide_reduced_20261122/oracle/harmonic_baseline');root.mkdir(parents=True,exist_ok=True)
    source=Path.home()/'pdvci-vscf-20261027/experiments/20261028_formamide_zaff'
    origin=Path.home()/'morpheus_fam/IR_FAM_20261024'
    cfg=np.load(origin/'DVR_NH2/chart.npz');field=np.load(source/'full_quartic/full_quartic_field.npz')
    metric=np.load(root.parent/'full_metric.npz');native=np.argsort((0,2,3,1,4,5,6,7,8,9,10,11))
    f=field['harmonic_cm']/cm;g=metric['g0'][np.ix_(native,native)]/(HESSIAN_EIGENVALUE_TO_CM**2/cm)
    s=cfg['sonic_displacement_per_q'];rows=np.vstack((s[:5],np.eye(12)[[0,2,3]]))
    mixed=build_mixed_gf_reference(f,g,rows)
    factors=np.sqrt(mixed.frequencies_cm/(cm*np.diag(mixed.force_constants)));factors[5:8]=1.
    mapping=mixed.displacement*factors[None,:]
    if np.max(abs(mapping[[0,2,3]][:,5:8]-np.eye(3)))>1e-8:raise ValueError('LAM coordinate identity changed')
    definitions=read_gic_definition_from_xyzin(origin/'DVR_NH2/smith.xyzin')
    chart=build_eckart_constrained_gic_chart(definitions,cfg['reference_A'],cfg['masses_amu'],tolerance=1e-12,max_iterations=80)
    points=[]
    for i in list(range(5))+list(range(8,12)):
        step=.01/factors[i] if i<5 else .1
        for multiple in (-2,-1,1,2):
            q=np.zeros(12);q[i]=multiple*step
            points.append(dict(id=f'diag{i:02d}_{multiple:+d}',mixed_q=q.tolist(),role='diagonal_gradient'))
    # All new LAM points are acquired before fitting. Reflected counterparts
    # follow the exact simultaneous out-of-plane inversion symmetry.
    for i,values in ((6,(3.5,4.,3.75)),(7,(2.5,3.,3.5,4.,3.75))):
        for value in values:
            q=np.zeros(12);q[i]=value
            points.append(dict(id=f'lam{i:02d}_{value:.2f}',mixed_q=q.tolist(),role='validation' if value==3.75 else 'LAM_diagonal_training'))
    if wagging_extension:
        points=[]
        for value in (1.75,2.,2.25,2.125):
            q=np.zeros(12);q[5]=value
            points.append(dict(id=f'lam05_{value:.2f}',mixed_q=q.tolist(),
                role='validation' if value==2.125 else 'LAM_diagonal_training'))
    if lam_source_control:
        points=[]
        for i,values in ((5,(.5,.75,1.,1.5)),(6,(1.,2.,3.)),(7,(.5,1.,2.))):
            for value in values:
                q=np.zeros(12);q[i]=value
                points.append(dict(id=f'lam{i:02d}_{value:.2f}',mixed_q=q.tolist(),role='LAM_source_acquisition_control'))
    for p in points:
        p['geometry_A']=chart.geometry_at_displacement_angstrom(s@mapping@np.array(p['mixed_q'])).tolist()
    request=dict(host=host,source_level='revDSD-PBEP86-D3BJ/jun-cc-pVTZ',points=points,
        new_gradient_jobs=len(points),maximum_concurrent_jobs=4,threads_per_job=8,memory_GB_per_job=64,
        common_hessian_reused=True,stretch_diagonals='VPT2 only',LAM_coordinates='same archived three odd amplitudes',
        reference_directions='five individual bond stretches, three LAM, four normal complementary modes',
        acquisition='only energy and Cartesian gradient; no electronic Hessian at displaced points')
    raw=json.dumps(request,sort_keys=True).encode();digest=hashlib.sha256(raw).hexdigest()
    request['sha256']=digest
    plan=root/('LAM_source_plan.json' if lam_source_control else 'wagging_domain_plan.json' if wagging_extension else 'acquisition_plan.json')
    if plan.exists() and json.loads(plan.read_text())['sha256']!=digest:raise ValueError('Acquisition plan changed; preserve the previous campaign')
    plan.write_text(json.dumps(request,indent=2)+'\n')
    np.savez(root/'mixed_gf.npz',mapping=mapping,frequencies_cm=mixed.frequencies_cm,
        f2=mapping.T@f@mapping,g0=np.linalg.inv(mapping)@g@np.linalg.inv(mapping).T,
        reference_A=cfg['reference_A'],masses_amu=cfg['masses_amu'],source_S=s)
    results=run_formamide_gradient_points(root,points,cfg,chart,definitions,mapping,origin,digest)
    (root/('LAM_source_acquired.json' if lam_source_control else 'wagging_domain_acquired.json' if wagging_extension else 'acquired.json')).write_text(json.dumps(dict(plan_sha256=digest,results=results),indent=2)+'\n')


def run_formamide_gradient_points(root,points,cfg,chart,definitions,mapping,origin,digest):
    """Shared checkpointed Gaussian Force acquisition; never displaced Hessians."""
    import subprocess,shutil
    from concurrent.futures import ThreadPoolExecutor
    from matrix_smith import build_gic_b_matrix
    from matrix_smith.curvilinear_tunneling import mass_eckart_align
    from matrix_gaussian.fchk import read_gaussian_fchk_point_result,_read_fchk_blocks
    bohr=.529177210903
    symbols=tuple(cfg.get('symbols',('C','O','N','H','H','H'))) if isinstance(cfg,dict) else ('C','O','N','H','H','H')
    molecule=cfg.get('molecule_name','Formamide HCAO') if isinstance(cfg,dict) else 'Formamide HCAO'
    route=cfg.get('electronic_route','revdsdpbep86d3/Gen 5D 7F') if isinstance(cfg,dict) else 'revdsdpbep86d3/Gen 5D 7F'
    basis=cfg.get('basis_section',f'@{origin}/jun-cc-pVTZ.gbs\n\n') if isinstance(cfg,dict) else f'@{origin}/jun-cc-pVTZ.gbs\n\n'
    workers=int(cfg.get('maximum_concurrent_jobs',4)) if isinstance(cfg,dict) else 4
    if not 1<=workers<=4:raise ValueError('One to four concurrent electronic jobs required')
    binary=shutil.which('gdv');formchk=shutil.which('formchk')
    if not binary or not formchk:raise RuntimeError('Qualified Gaussian DV runtime not available')
    def run(point):
        directory=root/point['id'];directory.mkdir(exist_ok=True);result=directory/'result.json'
        if result.exists():
            saved=json.loads(result.read_text())
            if saved['plan_sha256']!=digest:raise ValueError('Saved gradient belongs to another plan')
            return saved
        xyz=np.array(point['geometry_A']);coordinates='\n'.join(a+' '+' '.join(f'{v:.12f}' for v in x) for a,x in zip(symbols,xyz))
        content=f'%chk=state.chk\n%mem=64GB\n%nprocshared=8\n#p {route} NoSymm SCF=(Conver=10) Integral=SuperFineGrid Force\n\n{molecule} {point["id"]}\n\n0 1\n{coordinates}\n\n{basis}'
        inp=directory/'input.gjf';log=directory/'output.log'
        if inp.exists() and inp.read_text()!=content:raise ValueError('Gradient input changed')
        inp.write_text(content);tick=time.perf_counter()
        reused=point.get('reuse_fchk_path')
        if reused:
            parsed=read_gaussian_fchk_point_result(Path(reused))
            property_path=Path(reused)
        else:
            if not log.exists():
                scratch=directory/'scratch';scratch.mkdir(exist_ok=True)
                env=dict(os.environ,GAUSS_SCRDIR=str(scratch.resolve()))
                with inp.open() as stream,log.open('w') as output:
                    subprocess.run([binary],stdin=stream,stdout=output,stderr=subprocess.STDOUT,cwd=directory,env=env,check=True)
            if 'Normal termination' not in log.read_text(errors='replace'):raise RuntimeError('Incomplete gradient retained: '+str(directory))
            if not (directory/'state.fchk').exists():
                subprocess.run([formchk,'state.chk','state.fchk'],cwd=directory,stdout=subprocess.DEVNULL,check=True)
            property_path=directory/'state.fchk'
            parsed=read_gaussian_fchk_point_result(property_path)
        actual=parsed.cartesian_coordinates_bohr*bohr
        aligned,rotation=mass_eckart_align(actual,xyz,cfg['masses_amu'],return_rotation=True)
        if np.max(abs(aligned-xyz))>2e-7:raise ValueError('Electronic geometry does not match the requested chart point')
        gradient=(parsed.cartesian_gradient_hartree_per_bohr.reshape(-1,3)@rotation).ravel()/bohr
        b=np.asarray(build_gic_b_matrix(definitions,coordinates_angstrom=xyz).rows)
        tangent=np.linalg.solve(np.vstack((b,chart.rigid_constraint_rows)),np.vstack((cfg['sonic_displacement_per_q']@mapping,np.zeros((6,mapping.shape[1])))))
        blocks=_read_fchk_blocks(property_path)
        saved=dict(point,plan_sha256=digest,energy_hartree=parsed.total_energy_hartree,
            gradient_hartree_per_mixed_q=(gradient@tangent).tolist(),
            dipole_au=(np.asarray(blocks['Dipole Moment'])@rotation).tolist(),
            wall_seconds=time.perf_counter()-tick,reused_electronic_point=bool(reused),
            output_sha256=hashlib.sha256((property_path if reused else log).read_bytes()).hexdigest())
        result.write_text(json.dumps(saved,indent=2)+'\n');print('ACQUIRED',point['id'],saved['wall_seconds'],flush=True)
        return saved
    with ThreadPoolExecutor(max_workers=workers) as pool:results=list(pool.map(run,points))
    return results


def fit_baseline_diagonals():
    """Reuse the existing E/G/H exponential-polynomial fit in one dimension."""
    require_compute_host()
    fit_started=time.perf_counter()
    root=Path('docs/science/formamide_reduced_20261122/oracle/harmonic_baseline').resolve()
    os.environ['FAM_CAMPAIGN_ROOT']=str(root)
    os.environ['FAM_FIT_DEGREES']='4,6,8,10,12,14'
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/formamide_se'))
    import fit_three_hydrogen_surface as fit
    from matrix_architect.acquisition import _finite_difference_derivative_weights
    records=json.loads((root/'acquired.json').read_text())['results']
    if (root/'wagging_domain_acquired.json').exists():
        records+=json.loads((root/'wagging_domain_acquired.json').read_text())['results']
    if (root/'LAM_source_acquired.json').exists():
        records+=json.loads((root/'LAM_source_acquired.json').read_text())['results']
    source=np.load(Path.home()/'morpheus_fam/IR_FAM_20261024/DVR_three_H/native_modal_source_3D.npz')
    zero=int(np.argmin(np.linalg.norm(source['q'],axis=1)));float(source['energy_hartree'][zero])
    model=np.load(root/'mixed_gf.npz');sam=[]
    for i in list(range(5))+list(range(8,12)):
        rows=[d for d in records if d['id'].startswith(f'diag{i:02d}_')]
        q=np.array([d['mixed_q'][i] for d in rows]);g=np.array([d['gradient_hartree_per_mixed_q'][i] for d in rows])
        weights=_finite_difference_derivative_weights(q,maximum_derivative=3)
        f3,f4=weights[2:]@g
        sam.append(dict(index=i,f3_hartree=float(f3),f4_hartree=float(f4),
            gradient_curvature_hartree=float(weights[1]@g),harmonic_curvature_hartree=float(model['f2'][i,i]),
            source_points=[d['id'] for d in rows]))
    (root/'SAM_diagonal_derivatives.json').write_text(json.dumps(sam,indent=2)+'\n')
    results=[]
    for axis,native in enumerate((0,2,3)):
        select=np.all(abs(np.delete(source['q'],axis,axis=1))<1e-12,axis=1)
        q=source['q'][select,axis].tolist();energy=source['energy_hartree'][select].tolist()
        gradient=source['gradient_hartree_per_q'][select,native].tolist()
        hessian=source['hessian_hartree_per_q2'][select,native,native].tolist()
        # Only the common reference Hessian is used. Displaced points need
        # energies and gradients, even when archived Hessians also exist.
        mask=[abs(v)<1e-12 for v in q];validation=[axis==0 and abs(abs(v)-.75)<1e-10 for v in q]
        for row in records:
            if not row['id'].startswith(f'lam{axis+5:02d}_'):continue
            value=row['mixed_q'][axis+5]
            for sign in (1,-1):
                existing=[i for i,v in enumerate(q) if abs(v-sign*value)<1e-12]
                if existing:
                    i=existing[0];energy[i]=row['energy_hartree'];gradient[i]=sign*row['gradient_hartree_per_mixed_q'][axis+5]
                    mask[i]=False
                    continue
                q.append(sign*value);energy.append(row['energy_hartree'])
                gradient.append(sign*row['gradient_hartree_per_mixed_q'][axis+5]);hessian.append(0.)
                mask.append(False);validation.append(row['role']=='validation')
        n=len(q);observation=np.ones((3,n),bool);observation[2]=mask
        data=dict(q=np.array(q)[:,None],active_modes=np.array([0]),energy_hartree=np.array(energy),
            gradient_hartree_per_q=np.array(gradient)[:,None],hessian_hartree_per_q2=np.array(hessian)[:,None,None],
            validation=np.array(validation),observation_mask=observation,sample_budget=n)
        fit.OUT=root/(f'LAM{axis+1}_domain_fit' if axis==0 and (root/'wagging_domain_acquired.json').exists() else f'LAM{axis+1}_fit');fit.OUT.mkdir(exist_ok=True)
        potential=fit.fit_potential(data)
        if not potential['qualified_for_DVR'] and axis==0:
            # Extend the existing variable-projection fitter with a pole-free
            # rational feature family for a steep finite-coordinate wall.
            # The nuclear coordinate, acquisition and validation sets stay fixed.
            fit.save(fit.OUT/'previous_exponential_model.json',potential)
            potential=fit.fit_potential(data,family='rational')
        np.savez(fit.OUT/'source_observations.npz',**data)
        results.append(dict(axis=axis,degree=potential['degree'],qualified=potential['qualified_for_DVR'],
            heldout_energy_max_cm=potential['heldout_energy_max_cm'],box=potential['DVR_box_q'],fit_directory=str(fit.OUT)))
    (root/'LAM_fit_summary.json').write_text(json.dumps(results,indent=2)+'\n')
    (root/'field_fit_timing.json').write_text(json.dumps(dict(seconds=time.perf_counter()-fit_started,scope='All diagonal derivative recovery, candidate fits and independent validation; no electronic calls'))+'\n')
    print('BASELINE_DIAGONAL_FITS',json.dumps(results),flush=True)


def contract_baseline_lam(*,production_only=False):
    require_compute_host()
    from scipy.special import roots_legendre
    from matrix_dvr.sine_galerkin import sine_dvr_axis
    from matrix_pdvci import contracted_dvr_mode,save_mode_archive
    root=Path('docs/science/formamide_reduced_20261122/oracle/harmonic_baseline').resolve()
    os.environ['FAM_CAMPAIGN_ROOT']=str(root)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/formamide_se'))
    from mixed_NH_kinetic import prepare_metric
    from full_mode_operator import ACTIVE
    from fit_three_hydrogen_surface import evaluate
    source=Path.home()/'morpheus_fam/IR_FAM_20261024'
    previous={row['axis']:row for row in json.loads((root/'LAM_contraction.json').read_text()).get('cases',[])} if (root/'LAM_contraction.json').exists() else {}
    report=[];started=time.perf_counter()
    for axis in range(3):
        fit_directory=(root/'LAM1_domain_fit') if axis==0 and (root/'LAM1_domain_fit/selected_potential.json').exists() else root/f'LAM{axis+1}_fit'
        model=json.loads((fit_directory/'selected_potential.json').read_text())
        if not model['qualified_for_DVR']:raise ValueError('LAM diagonal failed independent validation')
        fit_sha=hashlib.sha256((fit_directory/'selected_potential.json').read_bytes()).hexdigest()
        old=previous.get(axis,{})
        history=list(old.get('history',[])) if old.get('fit_sha256')==fit_sha else []
        counts=(old['history'][-1]['primitive_functions'],) if production_only else (80,128,192,256,384,512)
        if production_only:history=[]
        bounds=model['DVR_box_q'][0]
        suffix='domain_' if fit_directory.name=='LAM1_domain_fit' else ''
        for count in counts:
            if history and count<=history[-1]['primitive_functions']:continue
            if history and history[-1]['maximum_ten_level_change_cm'] is not None and history[-1]['maximum_ten_level_change_cm']<1e-4:break
            x,w=roots_legendre(3*count);nodes=(bounds[0]+bounds[1])/2+(bounds[1]-bounds[0])*x/2;weights=w*(bounds[1]-bounds[0])/2
            points=np.zeros((len(nodes),12));points[:,axis]=nodes
            metric=prepare_metric(source,None,ACTIVE,metric_points=points)[:,axis,axis]
            if np.any(metric<=0):raise ValueError('LAM metric lost positivity within its acquired interval')
            rule=sine_dvr_axis(bounds,count,evaluation_points=nodes)
            b=rule['values']*np.sqrt(weights[:,None]);d=rule['derivatives']*np.sqrt(weights[:,None])
            kinetic=.5*d.T@(metric[:,None]*d)
            asym=float(np.max(abs(kinetic-kinetic.T)))
            if asym>1e-11*max(1.,float(np.max(abs(kinetic)))):raise ValueError("Kinetic quadrature lost Hermiticity beyond roundoff")
            kinetic=(kinetic+kinetic.T)/2
            grid=rule['nodes'];potential=evaluate(model,grid[:,None])[0]
            primitive={'p':-1j*b.T@d,'p_p':d.T@d,
                'p_q_p':d.T@(nodes[:,None]*d),'p_q_q_p':d.T@((nodes*nodes)[:,None]*d),
                'p_q':1j*d.T@(nodes[:,None]*b),'q_p':-1j*b.T@(nodes[:,None]*d),
                'p_q_q':1j*d.T@((nodes*nodes)[:,None]*b),'q_q_p':-1j*b.T@((nodes*nodes)[:,None]*d)}
            primitive['q_p_q']=.5*(primitive['p_q_q']+primitive['q_q_p'])
            mode=contracted_dvr_mode(grid,kinetic,potential,label=f'FAM_LAM{axis+1}',active_size=3,virtual_size=10,
                primitive_momentum=primitive['p'],primitive_operators=primitive,store_primitive_vectors=True)
            u=np.array(mode.metadata['primitive_vectors']);wave=b@u[:,:2]
            tail=np.sum(abs(wave[abs(nodes)>.85*max(abs(np.array(bounds)))])**2,axis=0)
            gaps=mode.energies_cm-mode.energies_cm[0]
            change=None if not history else float(np.max(abs(gaps-np.array(history[-1]['levels_cm']))))
            history.append(dict(primitive_functions=count,levels_cm=gaps.tolist(),first_two_outer_probability=tail.tolist(),
                maximum_ten_level_change_cm=change))
            if not production_only:save_mode_archive(root/f'LAM{axis+1}_{suffix}N{count}.npz',mode)
            if change is not None and change<1e-4:break
        count=history[-1]['primitive_functions']
        report.append(dict(axis=axis,history=history,fit_sha256=fit_sha,mode_archive=str(root/f'LAM{axis+1}_{suffix}N{count}.npz'),
            finite_interval_converged=(old.get('finite_interval_converged',False) if production_only else history[-1]['maximum_ten_level_change_cm']<1e-4),
            acquired_bounds=bounds,geometric_scalar='common reference constant; coordinate variation excluded from this inexpensive baseline',
            molecular_domain_accepted=False))
        (root/('LAM_production_timing.json' if production_only else 'LAM_contraction.json')).write_text(json.dumps(dict(cases=report,seconds=time.perf_counter()-started),indent=2)+'\n')
        print('CONTRACTED_LAM',axis,history[-1],flush=True)


def formamide_mixed_catalog(data):
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_zaff.reduced_internal import hybrid_coupling_neighborhood
    chart_path=Path.home()/'morpheus_fam/IR_FAM_20261024/DVR_NH2'
    chart=np.load(chart_path/'chart.npz');definition=read_gic_definition_from_xyzin(chart_path/'smith.xyzin')
    primitives={p.identifier:p for p in definition.primitives};response=chart['sonic_displacement_per_q']@data['mapping']
    bonds={};bends={};supports=[]
    for i in range(12):
        atoms=set();angles=[]
        if i<5:
            row=definition.gics[i]
            if len(row.coefficients)!=1:raise ValueError('The local stretching rows must be primitive bonds')
            primitive=primitives[row.coefficients[0][0]]
            if primitive.function!='R':raise ValueError('Local stretch is not an individual bond')
            bonds[i]=tuple(a-1 for a in primitive.atoms);atoms.update(bonds[i])
        else:
            for row,amplitude in zip(definition.gics,response[:,i]):
                if abs(amplitude)<=1e-10:continue
                for key,weight in row.coefficients:
                    if abs(weight)<=1e-12:continue
                    primitive=primitives[key];a=tuple(k-1 for k in primitive.atoms);atoms.update(a)
                    if primitive.function=='A':angles.append(a)
        supports.append(tuple(sorted(atoms)))
        if angles:bends[i]=tuple(sorted(set(angles)))
    catalog=hybrid_coupling_neighborhood(supports,bond_atoms=bonds,bend_memberships=bends)
    return catalog


def extend_formamide_mixed_reference(reference,data,modes,diagonal_first,g1,g2,field_path,output,*,assemble_only=False,block_closure=False,potential_only=False,complete_kinetic=False,include_potential=True):
    """Connect the existing chemical catalog, field and incremental X owners."""
    from matrix_pdvci.product_algebraic import (product_coordinate_terms,_product_resonance_split,update_product_reference)
    started=time.perf_counter();mapping=data['mapping'];w=reference.frequencies_cm
    catalog=formamide_mixed_catalog(data)
    pairs=set(catalog['near_pairs']);triples=set(catalog['geminal_triples']);lam=(5,6,7);sam=(0,1,2,3,4,8,9,10,11)
    def admitted(ids):
        support=tuple(sorted(set(ids)))
        if sum(i in lam for i in ids)%2:return False
        if len(support)<2:return False
        if block_closure:
            groups={('bond',i)if i<5 else ('LAM',)if i in lam else ('normal-bend',)for i in support}
            if len(groups)<=2:
                return not (all(i<5 for i in support) and support not in pairs)
        return support in pairs or (len(ids)==3 and support in triples)
    def factors(items):
        local=[];normal=[]
        # Preserve the ordering within every coordinate, including p q p.
        for i,word in items:(local if i in lam else normal).append(((lam if i in lam else sam).index(i),word))
        return tuple(local),tuple(normal)
    first=[];second=[];families=[]
    energy_gradient_source=Path(field_path).suffix=='.json'
    if energy_gradient_source:
        acquired=json.loads(Path(field_path).read_text())
        if not acquired['qualified']or acquired['full_force_field_constructed']or acquired['displaced_hessians']:
            raise ValueError('Only a qualified essential energy/gradient field is accepted')
        for row in (acquired['coefficients']if include_potential else ()):
            counts={int(i):int(k)+1 for i,k in row['word']};degree=sum(counts.values())
            ids=tuple(i for i,n in sorted(counts.items())for _ in range(n))
            if not admitted(ids):raise ValueError('Acquired coefficient violates the frozen chemical catalog')
            value=float(row['coefficient_hartree'])*219474.6313705
            local,normal=factors((i,'_'.join('q'*n))for i,n in counts.items())
            (first if degree==3 else second).append((value,local,normal))
            families.append(dict(kind='potential',indices=ids,coefficient_cm=value))
    else:
        field=np.load(field_path)
        for degree,key in ((3,'cubic_cm'),(4,'quartic_cm')):
            tensor=(np.einsum('abc,ai,bj,ck->ijk',field[key],mapping,mapping,mapping,optimize=True) if degree==3 else
                np.einsum('abcd,ai,bj,ck,dl->ijkl',field[key],mapping,mapping,mapping,mapping,optimize=True))
            for ids in combinations_with_replacement(range(12),degree):
                if not include_potential or not admitted(ids):continue
                counts=Counter(ids);value=float(tensor[ids])/np.prod([factorial(k)for k in counts.values()])
                if abs(value)<1e-10:continue
                local,normal=factors((i,'_'.join('q'*n))for i,n in counts.items())
                (first if degree==3 else second).append((value,local,normal))
                families.append(dict(kind='potential',indices=ids,coefficient_cm=value))
    # Kinetic coefficients are geometric information. The complete-kinetic
    # control never applies the chemical potential catalogue to them.
    # Pure SAM diagonal terms already belong to the saved starting reference;
    # pure LAM metric variations are included here as well as all mixed terms.
    def kinetic_admitted(ids):
        if not complete_kinetic:return admitted(ids)
        support=set(ids)
        return len(support)>1 or next(iter(support))in lam
    # i,j and k,l are summed, so the prefactors remain 1/2 and 1/4.
    for i,j,k in product(range(12),repeat=3):
        if not potential_only and kinetic_admitted((i,j,k)) and abs(g1[i,j,k])>1e-10:
            local,normal=factors(((i,'p'),(k,'q'),(j,'p')))
            first.append((.5*float(g1[i,j,k]),local,normal))
    for i,j,k,l in product(range(12),repeat=4):
        if not potential_only and kinetic_admitted((i,j,k,l)) and abs(g2[i,j,k,l])>1e-10:
            local,normal=factors(((i,'p'),(k,'q'),(l,'q'),(j,'p')))
            second.append((.25*float(g2[i,j,k,l]),local,normal))
    if assemble_only:
        return first,second,dict(catalog=catalog,potential_families=families,first_input_terms=len(first),second_input_terms=len(second),
            source_field_sha256=hashlib.sha256(field_path.read_bytes()).hexdigest(),block_covariance_closure=block_closure,new_electronic_jobs=0,external_state_sums=0)
    a=product_coordinate_terms(w,modes,first);b=product_coordinate_terms(w,modes,second)
    a._assert_adjoint();b._assert_adjoint()
    # Transport only the new first-grade interaction through the diagonal
    # contact already used by the saved protected reference. This reuses its
    # acquired diagonal derivatives, not any external-state summation.
    diagonal=product_coordinate_terms(w,modes,diagonal_first)
    _,d1=_product_resonance_split(diagonal,w,reference.local_energies_cm,reference.resonance_window_cm)
    b=b+a.commutator(d1)
    audit=dict(catalog=catalog,potential_families=families,potential_only=potential_only,
        complete_kinetic=complete_kinetic,potential_increment_added=include_potential,
        kinetic_scope='all acquired metric derivatives through second order; no chemical filter'if complete_kinetic else 'legacy chemically restricted metric control',
        kinetic_increment_added=not potential_only,first_input_terms=len(first),second_input_terms=len(second),
        first_normal_words=len(a.coefficients),second_normal_words=len(b.coefficients),source_field_sha256=hashlib.sha256(field_path.read_bytes()).hexdigest(),
        original_diagonal_stretching_terms_promoted=False,external_state_sums=0,new_electronic_jobs=0,
        field_source='essential energy/gradient residual'if energy_gradient_source else 'archived full-field Hessian control',
        acquisition_scope='Only the frozen essential energy/gradient observations; no displaced Hessians or complete anharmonic field'if energy_gradient_source else 'Mixed derivatives recovered from the archived full-field axis Hessians; their recorded cost is included, with shared-response overlaps counted once.')
    (output/'mixed_interaction_catalog.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('MIXED_INCREMENT_INPUT',len(first),len(second),len(a.coefficients),len(b.coefficients),flush=True)
    updated=update_product_reference(reference,a,b,defer_properties=True)
    audit['increment_seconds']=time.perf_counter()-started
    print('MIXED_INCREMENT_READY',audit['increment_seconds'],flush=True)
    return updated,audit


def prepare_coupled_formamide_reference(data,modes,diagonal_first,g1,g2,field_path,baseline_path,output,keep,*,kinetic_control=None):
    """Prune the physical coupled LAM block; reuse the unchanged SAM X."""
    from matrix_pdvci.vp2td_input import load_reference
    from matrix_pdvci.product_algebraic import (ProductBosonPolynomial,product_coordinate_terms,
        contract_product_polynomial,embed_saved_sam_reference,update_product_reference,_product_resonance_split)
    from matrix_pdvci.algebraic import GradedBosonOperator
    from matrix_dvr.next_generation import solve_sparse_levels
    started=time.perf_counter();old,previous_provenance=load_reference(baseline_path,use_native=False)
    first,second,audit=extend_formamide_mixed_reference(old,data,modes,diagonal_first,g1,g2,field_path,output,
        assemble_only=True,block_closure=kinetic_control is None,
        complete_kinetic=kinetic_control=='quadratic',
        include_potential=kinetic_control!='quadratic',potential_only=kinetic_control=='essential')
    w=old.frequencies_cm;dims=old.bare.zero.finite_dimensions;z=(0,)*9
    local=list(product(*(range(n)for n in dims)));vacuum=[(*n,*z)for n in local];parity=(-1)**np.sum(local,axis=1)
    cache=output.parent.parent/'coupled_mixed_refinement/coupled_LAM_DVR.npz';cold=0.
    common=None
    if kinetic_control=='quadratic':
        content=hashlib.sha256((hashlib.sha256(baseline_path.read_bytes()).hexdigest()+
            hashlib.sha256(g1.tobytes()+g2.tobytes()).hexdigest()+'complete-geometric-kinetic-unscreened-DVR.v2').encode()).hexdigest()
        cache=output.parent/f'coupled_LAM_DVR_{content[:16]}.npz'
    elif kinetic_control=='essential':
        common_directory=output.parent.parent/'complete_kinetic_quadratic'/f'K{keep}'
        references=tuple(common_directory.glob('complete_reference_*.npz'))
        if len(references)!=1:raise ValueError('Prepare the contracted common kinetic reference first')
        common,common_provenance=load_reference(references[0],use_native=False)
        cache=Path(common_provenance['mixed_increment']['coupled_DVR_cache'])
        if not cache.exists():raise ValueError('Saved common kinetic contraction is missing')
    if cache.exists():
        saved=np.load(cache);e=saved['energies_cm'];u=saved['vectors'];signs=saved['parities'];cold=float(saved['cold_seconds'])
    else:
        tick=time.perf_counter();pieces=[]
        for poly in old.bare.components:
            finite=ProductBosonPolynomial(9,dims,{k:v for k,v in poly.coefficients.items()if k[2] and not any(k[0]+k[1])})
            pieces.append(finite)
        for terms in (first,second):pieces.append(product_coordinate_terms(w,modes,[term for term in terms if not term[2]]))
        h=sum((piece.matrix(vacuum)for piece in pieces)).tocsr();h=.5*(h+h.getH())
        if kinetic_control:
            # Retain every acquired kinetic coefficient, including small
            # symmetry-breaking source roundoff. No parity block is removed.
            e,u=solve_sparse_levels(h,levels=64)
            signs=np.einsum('ia,i,ia->a',u.conj(),parity,u).real
        else:
            values=[];columns=[];labels=[]
            for sign in (1,-1):
                ids=np.flatnonzero(parity==sign);levels,rotation=solve_sparse_levels(h[ids][:,ids],levels=32)
                full=np.zeros((len(local),len(levels)),complex);full[ids]=rotation
                values.extend(levels);columns.append(full);labels.extend([sign]*len(levels))
            order=np.argsort(values);e=np.array(values)[order];u=np.column_stack(columns)[:,order];signs=np.array(labels)[order]
        if min(e)<-1e-7:raise ValueError('The coupled LAM field has a nonphysical negative local level')
        cold=time.perf_counter()-tick
        np.savez(cache,energies_cm=e,vectors=u,parities=signs,states=np.array(local),cold_seconds=cold)
        print('COUPLED_LAM_DVR_SAVED',len(e),cold,str(cache),flush=True)
    if not 1<keep<len(e) or not kinetic_control and e[keep-1]>=min(max(e[signs==1]),max(e[signs==-1])):
        raise ValueError('Coupled DVR sector sequences do not cover this contraction')
    rotation=u[:,:keep];p=signs[:keep]
    projection_workspace={}
    project=lambda poly:contract_product_polynomial(poly,rotation,workspace=projection_workspace)
    def symmetry(poly,sign=1):
        if kinetic_control:return poly
        coefficient={}
        for key,value in poly.coefficients.items():
            m=np.array(value,copy=True);forbidden=p[:,None]*p[None,:]!=sign
            if np.max(abs(m[forbidden]),initial=0)>1e-7*max(1.,float(np.max(abs(m),initial=0))):raise ValueError('Coupled basis fails reflection covariance')
            m[forbidden]=0;coefficient[key]=m
        return type(poly)(poly.sam_modes,poly.lam_dimension,coefficient)
    if common is None:
        properties={}
        for name,grades in old.bare_properties.items():
            sign=(-1 if name=='mu2' or name in ('character0','character2','character3') else 1)
            properties[name]=GradedBosonOperator(*(symmetry(project(poly),sign)for poly in grades.components))
        base=embed_saved_sam_reference(old,e[:keep],properties)
    else:base=common
    # Pure finite terms already enter the common DVR Hamiltonian. The
    # potential-only refinement instead adds all selected potential terms
    # in that same frozen contracted frame, including finite-only terms.
    a=project(product_coordinate_terms(w,modes,[t for t in first if common is not None or t[2]]))
    b=project(product_coordinate_terms(w,modes,[t for t in second if common is not None or t[2]]))
    diagonal=product_coordinate_terms(w,modes,diagonal_first)
    _,d1=_product_resonance_split(diagonal,w,old.local_energies_cm,old.resonance_window_cm)
    d1=project(d1)
    a=symmetry(a);b=symmetry(b+a.commutator(d1))
    ref=update_product_reference(base,a,b,defer_properties=True)
    audit.update(retained_coupled_LAM_states=keep,one_dimensional_functions=list(dims),coupled_DVR_energies_cm=e[:keep].tolist(),
        coupled_DVR_cache=str(cache),common_kinetic_control=kinetic_control,
        mixed_kinetic_reference_reused=common is not None,
        cold_DVR_seconds=cold,new_reference_seconds=time.perf_counter()-started,reused_SAM_X=True,
        original_diagonal_stretching_terms_promoted=False,external_state_sums=0,
        source_reference_signature=old.partition_signature,
        acquisition_scope='Qualified selected E/G potential and geometric kinetic operators; no new electronic jobs'if kinetic_control else 'Existing full-field axis Hessians; mixed-field acquisition counted, with common-response overlaps counted once')
    (output/'mixed_interaction_catalog.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('COUPLED_REFERENCE_READY',keep,audit['new_reference_seconds'],e[:4].tolist(),flush=True)
    return ref,dict(previous_provenance,mixed_increment=audit,
        model='coupled pruned three-LAM DVR plus the essential mixed anharmonic field; saved SAM X reused')


def solve_harmonic_baseline(*, maximum_selected=160, mixed_refinement=False, coupled_lam_keep=None, maximum_quanta=3, essential_field_path=None, target_modes=None, operators_only=False, connected_domain=False,potential_only=False,kinetic_control=None):
    require_compute_host()
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    from matrix_pdvci import load_mode_archive
    from matrix_pdvci.product_algebraic import product_reference_with_accurate_modes
    from matrix_pdvci.algebraic import PDVCI,protect_diagonal_stretches
    from matrix_pdvci.algebraic_selection import rank_promotions
    from matrix_pdvci.vp2td_input import save_reference,load_reference
    from matrix_pdvci.runtime import coefficient_memory_policy
    root=Path('docs/science/formamide_reduced_20261122/oracle/harmonic_baseline')
    data=np.load(root/'mixed_gf.npz');mapping=data['mapping'];inverse=np.linalg.inv(mapping)
    cm=219474.6313705;scale=HESSIAN_EIGENVALUE_TO_CM**2/cm
    sam=(0,1,2,3,4,8,9,10,11);lam=(5,6,7)
    contraction=json.loads((root/'LAM_contraction.json').read_text())
    if len(contraction['cases'])!=3:raise ValueError('All three contracted LAM must be available')
    mode_paths=tuple(Path(case['mode_archive']) for case in contraction['cases'])
    modes=tuple(load_mode_archive(p) for p in mode_paths)
    frequencies=np.sqrt(np.diag(data['f2'])*np.diag(data['g0']))*HESSIAN_EIGENVALUE_TO_CM
    source=np.load(root.parent/'full_metric.npz');reorder=np.argsort((0,2,3,1,4,5,6,7,8,9,10,11))
    g1=source['g1'][np.ix_(reorder,reorder,reorder)]
    g2=source['g2'][np.ix_(reorder,reorder,reorder,reorder)]
    g1=np.einsum('ia,jb,abc,ck->ijk',inverse,inverse,g1,mapping,optimize=True)
    g2=np.einsum('ia,jb,abcd,ck,dl->ijkl',inverse,inverse,g2,mapping,mapping,optimize=True)
    def factors(items):
        local=[];normal=[]
        for i,word in items:
            (local if i in lam else normal).append(((lam if i in lam else sam).index(i),word))
        return tuple(local),tuple(normal)
    first=[];second=[]
    for row in json.loads((root/'SAM_diagonal_derivatives.json').read_text()):
        i=row['index'];j=sam.index(i)
        first.extend(((cm*row['f3_hartree']/6,(),((j,'q_q_q'),)),(.5*g1[i,i,i],(),((j,'p_q_p'),))))
        second.extend(((cm*row['f4_hartree']/24,(),((j,'q_q_q_q'),)),(.25*g2[i,i,i,i],(),((j,'p_q_q_p'),))))
    diagonal_first=tuple(first)
    f2=data['f2']*cm;g0=data['g0']*scale
    for i in range(12):
        for j in range(i):
            if (i in lam)!=(j in lam):
                # The archived Cartesian Hessian is text-rounded. Enforce
                # exact planar reflection only within its declared precision.
                if max(abs(f2[i,j]),abs(g0[i,j]))>1e-4:raise ValueError('Planar reflection unexpectedly couples odd/even harmonic coordinates')
                continue
            for value,word in ((f2[i,j],'q'),(g0[i,j],'p')):
                if value:
                    local,normal=factors(((i,word),(j,word)));first.append((float(value),local,normal))
    # Both calculations use this same archived response surface. Its original
    # acquisition is a shared cost, not a claimed reduced-field saving.
    dip=np.load(Path.home()/'pdvci_xh_20261117/formamide_dipole_tensors.npz')
    tensors=[np.einsum('ca,ai->ci',dip['first'],mapping),
        np.einsum('cab,ai,bj->cij',dip['second'],mapping,mapping,optimize=True),
        np.einsum('dabc,ai,bj,ck->dijk',dip['third'],mapping,mapping,mapping,optimize=True)]
    properties={}
    for component in range(3):
        grades=[[],[],[]]
        for degree,tensor in enumerate(tensors,1):
            for ids in combinations_with_replacement(range(12),degree):
                counts=Counter(ids);value=float(tensor[(component,*ids)])/np.prod([factorial(k) for k in counts.values()])
                if not value:continue
                local,normal=factors((i,'_'.join('q'*count)) for i,count in counts.items())
                grades[degree-1].append((value,local,normal))
        properties[f'mu{component}']=tuple(grades)
    for old in range(12):
        linear=[]
        for new in range(12):
            if mapping[old,new]:
                local,normal=factors(((new,'q'),));linear.append((float(mapping[old,new]),local,normal))
        properties[f'character{old}']=(linear,(),())
    inputs=[root/'mixed_gf.npz',root/'SAM_diagonal_derivatives.json',root.parent/'full_metric.npz',*mode_paths,
        Path.home()/'pdvci_xh_20261117/formamide_dipole_tensors.npz']
    input_identity=hashlib.sha256(''.join(hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs).encode()).hexdigest()
    if essential_field_path is not None and (not mixed_refinement or maximum_selected<2 or
            coupled_lam_keep is not None and kinetic_control is None):
        raise ValueError('Essential E/G production requires a positive declared resource budget and the existing target solver')
    output=root.parent/'essential_eg_refinement'if essential_field_path is not None else root.parent/'mixed_refinement' if mixed_refinement else root
    if potential_only:
        if essential_field_path is None:raise ValueError('Potential-only control requires the qualified essential field')
        output=root.parent/'essential_eg_potential_only'
    if kinetic_control is not None:
        if kinetic_control not in ('quadratic','essential')or essential_field_path is None:
            raise ValueError('Complete-kinetic comparison requires its qualified potential field')
        output=root.parent/f'complete_kinetic_{kinetic_control}'
    output.mkdir(exist_ok=True)
    baseline_identity=input_identity
    if mixed_refinement:
        field_path=Path(essential_field_path)if essential_field_path is not None else Path.home()/'pdvci-vscf-20261027/experiments/20261028_formamide_zaff/full_quartic/full_quartic_field.npz'
        field_digest=hashlib.sha256(field_path.read_bytes()).hexdigest()
        checkpoint=output/'mixed_refinement.json'
        if checkpoint.exists():
            previous=json.loads(checkpoint.read_text());saved=previous['provenance']
            if saved['baseline_input_sha256']!=baseline_identity or saved['mixed_increment']['source_field_sha256']!=field_digest:
                raise ValueError('Mixed-field checkpoint has another frozen physical source')
            input_identity=saved['input_sha256']
        else:
            input_identity=hashlib.sha256((input_identity+field_digest+'hybrid-neighbor-geminal.v1'+
                ('potential-only.v1'if potential_only else '')+
                (f'complete-kinetic-{kinetic_control}.v1'if kinetic_control else '')).encode()).hexdigest()
    if coupled_lam_keep is not None:
        output=(root.parent/f'complete_kinetic_{kinetic_control}'if kinetic_control else root.parent/'coupled_mixed_refinement')/f'K{coupled_lam_keep}'
        output.mkdir(parents=True,exist_ok=True)
        input_identity=hashlib.sha256((baseline_identity+hashlib.sha256(field_path.read_bytes()).hexdigest()+
            str(coupled_lam_keep)+'primitive-block-covariant.v2'+
            (f'complete-geometric-kinetic-{kinetic_control}.v1'if kinetic_control else '')).encode()).hexdigest()
    start=time.perf_counter();path=output/f'complete_reference_{input_identity[:12]}.npz'

    with coefficient_memory_policy(8*1024**3):
        if path.exists():
            needed_characters=None if target_modes is None else set(target_modes)|({0,2,3}if coupled_lam_keep is not None else set())
            requested_properties=None if needed_characters is None else [f'mu{i}'for i in range(3)]+[f'character{k}'for k in sorted(needed_characters)]
            reference,provenance=load_reference(path,use_native=False,properties=requested_properties)
            if provenance['input_sha256']!=input_identity:raise ValueError('Saved reference uses another field or DVR basis')
        elif coupled_lam_keep is not None:
            base_path=root/f'complete_reference_{baseline_identity[:12]}.npz'
            reference,provenance=prepare_coupled_formamide_reference(data,modes,diagonal_first,g1,g2,field_path,base_path,output,coupled_lam_keep,kinetic_control=kinetic_control)
            provenance.update(input_sha256=input_identity,baseline_input_sha256=baseline_identity)
            save_reference(path,reference,provenance=provenance,
                storage='directory'if kinetic_control else 'compressed')
        elif mixed_refinement:
            base_path=root/f'complete_reference_{baseline_identity[:12]}.npz'
            if kinetic_control=='essential':
                candidates=tuple((root.parent/'complete_kinetic_quadratic').glob('complete_reference_*.npz'))
                if len(candidates)!=1:raise ValueError('Prepare the common complete-kinetic X once before adding the potential')
                base_path=candidates[0]
            reference,base_provenance=load_reference(base_path,use_native=False)
            reference,increment_audit=extend_formamide_mixed_reference(reference,data,modes,diagonal_first,g1,g2,field_path,output,
                potential_only=potential_only or kinetic_control=='essential',
                complete_kinetic=kinetic_control=='quadratic',include_potential=kinetic_control!='quadratic')
            provenance=dict(base_provenance,input_sha256=input_identity,baseline_input_sha256=baseline_identity,
                mixed_increment=increment_audit,common_kinetic_control=kinetic_control,
                model='neighbor-pair anharmonicity and geminal cubic refinement of the harmonic-coupled starting model')
            save_reference(path,reference,provenance=provenance)
        else:
            reference=product_reference_with_accurate_modes(tuple(frequencies[list(sam)]),modes,first,second,
                properties=properties,resonance_window_cm=1e-8,compact_preparation=False)
            reference=protect_diagonal_stretches(reference,tuple(range(9)))
            provenance=dict(model='harmonically coupled anharmonic oscillators; five primitive stretches, three DVR LAM, four normal modes',
                diagonal_stretches='VPT2; never variational quartic ladders',
                common_response='same archived curvilinear dipole surface as GVPT2',
                response_acquisition_cost_shared=True,preparation_seconds=time.perf_counter()-start,input_sha256=input_identity)
            save_reference(path,reference,provenance=provenance)
    if essential_field_path is not None:
        raw_path=output/'acquired_operator_terms.json'
        if not raw_path.exists():
            first_terms,second_terms,audit=extend_formamide_mixed_reference(reference,data,modes,diagonal_first,g1,g2,field_path,output,
                assemble_only=True,potential_only=potential_only or kinetic_control=='essential',
                complete_kinetic=kinetic_control=='quadratic',include_potential=kinetic_control!='quadratic')
            raw_path.write_text(json.dumps(dict(first=first_terms,second=second_terms,diagonal_first=diagonal_first,
                source_X_input_sha256=baseline_identity,frequencies_cm=reference.frequencies_cm,
                source_field_sha256=hashlib.sha256(field_path.read_bytes()).hexdigest()),indent=2)+'\n')
        if operators_only:return json.loads(raw_path.read_text())
    if coupled_lam_keep is not None:
        zsam=(0,)*9
        local_character=np.array([abs(reference.bare_properties[f'character{k}'].zero.coefficients[zsam,zsam][0,1:])**2 for k in (0,2,3)])
        _,chosen=linear_sum_assignment(-local_character)
        targets=[(0,)+zsam]+[(int(i)+1,)+zsam for i in chosen]
        targets+=[(0,)+tuple(int(i==j)for i in range(9))for j in range(9)]
    else:
        targets=[(0,)*12]+[tuple(int(i==j) for i in range(12)) for j in range(12)]
    if target_modes is not None:
        output=output/('targets_'+'_'.join(str(k+1)for k in target_modes)+('_connected' if connected_domain else ''));output.mkdir(exist_ok=True)
        provenance=dict(provenance,target_modes=list(target_modes),resource_budget_is_convergence_criterion=False)
    if connected_domain:
        provenance=dict(provenance,candidate_policy='existing bare H1/H2 connected products',
            candidate_energy_ceiling_cm=4500.,maximum_stretch_occupation=1,
            local_factor_count=len(reference.local_energies_cm)if hasattr(reference,'local_energies_cm')else 1,stretch_sam_modes=list(range(5)),
            frequency_tolerance_cm=.2,intensity_relative_tolerance=.01)
    # The reference order is three finite LAM factors followed by nine SAM.
    initial=targets
    tracking_frame=None
    if kinetic_control and coupled_lam_keep is not None and target_modes is not None:
        # The common DVR cache orders all retained eigenvectors once. A
        # smaller contraction therefore supplies compatible selected products
        # as an initial guess, without changing the new operator or claiming
        # convergence from a calculation in the smaller basis.
        parent=root.parent/f'complete_kinetic_{kinetic_control}'
        smaller=sorted((int(p.name[1:]),p)for p in parent.glob('K[0-9]*')
            if p.name[1:].isdigit()and int(p.name[1:])<coupled_lam_keep)
        for _,candidate in reversed(smaller):
            previous_dir=candidate/output.name
            previous_record=previous_dir/'mixed_refinement.json'
            if not previous_record.exists():continue
            prior=json.loads(previous_record.read_text())
            if not prior['selected_converged']:continue
            if prior['provenance']['baseline_input_sha256']!=baseline_identity:continue
            if prior['provenance']['mixed_increment']['source_field_sha256']!=field_digest:continue
            if prior['provenance']['mixed_increment'].get('coupled_DVR_cache')!=provenance['mixed_increment'].get('coupled_DVR_cache'):continue
            previous_solution=np.load(previous_dir/'mixed_refinement_solution.npz')
            previous_states=previous_solution['states']
            tracking_frame=(previous_states,previous_solution['vectors'][:,previous_solution['tracked_roots']])
            initial=list(dict.fromkeys([*targets,*map(tuple,previous_states)]))
            provenance=dict(provenance,selected_seed=str(previous_dir),
                selected_seed_sha256=hashlib.sha256(previous_record.read_bytes()).hexdigest(),
                seed_is_convergence_claim=False)
            break
    if mixed_refinement and coupled_lam_keep is None and essential_field_path is None:
        initial=list(map(tuple,np.load(root/'coupled_baseline_solution.npz')['states']))
    solver=PDVCI(reference,initial,max_states=maximum_selected)
    lam_levels=[m.energies_cm-m.energies_cm[0] for m in modes]
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/formamide_se'))
    from full_mode_operator import occupations
    sam_candidates=tuple(s for s in occupations(9,maximum_quanta)if all(s[i]<=1 for i in range(5)))
    sam_ranking=np.asarray(sam_candidates)@frequencies[list(sam)]
    if coupled_lam_keep is None:
        domain=tuple((*l,*sam_candidates[j]) for l in product(range(10),repeat=3)
            for j in np.flatnonzero(sam_ranking+sum(lam_levels[i][k]for i,k in enumerate(l))<4500))
    else:
        lam_ranking=np.array(reference.lam_energies_cm);lam_ranking-=lam_ranking[0]
        domain=tuple((i,*sam_candidates[j])for i in range(coupled_lam_keep)
            for j in np.flatnonzero(lam_ranking[i]+sam_ranking<4500))
    provenance=dict(provenance,candidate_sam_max_quanta=None if connected_domain else maximum_quanta,candidate_states=len(domain),
        frequency_tolerance_cm=.2 if essential_field_path is not None or connected_domain else .05,
        intensity_relative_tolerance=.01 if essential_field_path is not None or connected_domain else .001,
        selected_product_limit=maximum_selected,diagonal_stretching_ladders_promoted=False)
    history=[];last=None;stable=0;previous_seconds=0.
    checkpoint=output/('mixed_refinement.json'if mixed_refinement else 'coupled_baseline.json')
    if checkpoint.exists():
        previous=json.loads(checkpoint.read_text())
        if previous['provenance']['input_sha256']!=input_identity:raise ValueError('Cannot resume another operator')
        if previous['selected_converged'] and (connected_domain and previous['provenance'].get('candidate_policy')=='existing bare H1/H2 connected products' or
                not connected_domain and previous['provenance'].get('candidate_sam_max_quanta',3)==maximum_quanta):
            print('MIXED_CHECKPOINT_ALREADY_CONVERGED',flush=True);return
        saved=np.load(output/('mixed_refinement_solution.npz'if mixed_refinement else 'coupled_baseline_solution.npz'))
        tracking_frame=(saved['states'],saved['vectors'][:,saved['tracked_roots']])
        solver=PDVCI(reference,tuple(map(tuple,saved['states'])),max_states=maximum_selected)
        history=previous['history'];last=(np.array(history[-1]['origins_cm']),np.array(history[-1]['intensities_km_mol']))
        previous_seconds=previous['nuclear_seconds'];roots=saved['tracked_roots']
        if len(solver.states)>=maximum_selected:raise ValueError('A finite larger selected budget is required to continue')
        partners,_=rank_promotions(reference,solver.states,saved['vectors'][:,roots],saved['energies_cm'][roots],domain,
            min(16,maximum_selected-len(solver.states)),property_weight=.01,property_components=('mu0','mu1','mu2'),property_transitions=tuple((0,i)for i in range(1,len(roots))) if mixed_refinement else None,
            target_moments={f'mu{k}':saved['transition_matrices'][k][np.ix_(roots,roots)] for k in range(3)} if mixed_refinement else None)
        if not partners:
            if set(domain)<=set(solver.states):
                previous['provenance']=provenance;previous['declared_selection_domain_exhausted']=True
                checkpoint.write_text(json.dumps(previous,indent=2)+'\n');return previous
            raise ValueError('No new significant connected partner in the declared candidate domain')
        solver.promote(partners)
    return iterate_formamide_targets(reference,solver,targets,domain,output,provenance,maximum_selected,history,last,stable,previous_seconds,start,mixed_refinement,target_modes=target_modes,tracking_frame=tracking_frame)


def iterate_formamide_targets(reference,solver,targets,domain,output,provenance,maximum_selected,history,last,stable,previous_seconds,start,mixed_refinement,target_modes=None,tracking_frame=None,compact_moments=False):
    from matrix_pdvci.algebraic_selection import rank_promotions
    from matrix_pdvci.recycled_roots import embedded_root_overlaps,assign_roots_by_overlap_and_character
    host=require_compute_host()
    target_modes=tuple(range(12))if target_modes is None else tuple(target_modes)
    if last is not None and not history:
        history=[dict(products=len(solver.states),origins_cm=np.asarray(last[0]).tolist(),
            intensities_km_mol=np.asarray(last[1]).tolist(),continued_reference=True)]
    property_refinement=mixed_refinement or provenance.get('candidate_policy')=='existing bare H1/H2 connected products'
    while True:
        if provenance.get('mandatory_first_order_mixing_threshold')is not None:
            selected=set(solver.states);e0=reference.energy_values(((0,)*len(solver.states[0]),))[0]
            limits=provenance.get('sam_occupation_limits')
            allowed=lambda s:s in selected or all(n<=1 for n in s[1:6])and (limits is None or all(n<=m for n,m in zip(s[1:],limits)))and reference.energy_values((s,))[0]-e0<provenance['candidate_energy_ceiling_cm']
            closed=reference.resonance_closure(solver.states,max_states=maximum_selected,allowed_states=allowed,
                first_order_mixing_threshold=provenance['mandatory_first_order_mixing_threshold'])
            if set(closed)!=selected:
                solver.promote(closed)
                print('MANDATORY_RESONANCE_CLOSURE',len(selected),len(solver.states),flush=True)
        if provenance.get('candidate_policy')=='existing bare H1/H2 connected products':
            candidates=solver.connected_candidates(energy_ceiling_cm=provenance['candidate_energy_ceiling_cm'],
                sam_occupation_limits=provenance.get('sam_occupation_limits'))
            nlocal=provenance['local_factor_count'];stretch=provenance['stretch_sam_modes']
            candidates=tuple(s for s in candidates if all(s[nlocal+i]<=provenance['maximum_stretch_occupation'] for i in stretch))
            if provenance.get('sam_occupation_limits')is not None:
                candidates=tuple(s for s in candidates if all(n<=m for n,m in zip(s[nlocal:],provenance['sam_occupation_limits'])))
            if candidates:
                e0=reference.energy_values(((0,)*len(solver.states[0]),))[0]
                levels=reference.energy_values(candidates)-e0
                domain=tuple(sorted(set(domain)|{s for s,e in zip(candidates,levels) if e<provenance['candidate_energy_ceiling_cm']}))
        if provenance.get('targeted_eigenpairs') and tracking_frame is not None and len(solver.states)>128:
            from matrix_trinity.vibronic_recycled_subspace import embed_recycled_vectors
            guess=embed_recycled_vectors(tracking_frame[0],np.asarray(solver.states),tracking_frame[1])
            result=solver.solve(roots=len(targets),matrix_free=False,tracked_vectors=guess)
        else:result=solver.solve(roots=len(solver.states),matrix_free=False)
        weights=abs(result.vectors[[solver.states.index(t) for t in targets]])**2
        overlap=None if tracking_frame is None else embedded_root_overlaps(*tracking_frame,solver.states,result.vectors)
        ground_roots,ground_tracking=assign_roots_by_overlap_and_character(weights[:1],None if overlap is None else overlap[:1])
        ground=int(ground_roots[0]);excited=np.flatnonzero(result.energies_cm>result.energies_cm[ground]+1e-8)
        character=np.array([abs(result.transition_moments(f'character{k}',bra_roots=(ground,),ket_roots=excited)[0])**2 for k in target_modes])
        assigned,tracking=assign_roots_by_overlap_and_character(character,None if overlap is None else overlap[1:,excited],
            minimum_relative_character=provenance.get('minimum_relative_character'))
        roots=np.array([ground,*excited[assigned]])
        if len(roots) != len(targets) or len(set(roots)) != len(roots):
            raise ValueError('Each vibrational target must be assigned a distinct eigenstate')
        e=result.energies_cm[roots];gaps=e-e[0]
        moments=np.stack([result.transition_moments(f'mu{k}',bra_roots=roots,ket_roots=roots)if compact_moments else result.transition_moments(f'mu{k}') for k in range(3)])
        target_moments=moments if compact_moments else moments[:,roots][:,:,roots]
        intensity=16.194107547*gaps*np.sum(abs(target_moments[:,0,:])**2,axis=0)
        de=di=None
        if last is not None:
            de=float(np.max(abs(gaps[1:]-last[0][1:])))
            di=float(np.max(abs(intensity[1:]-last[1][1:])/(1e-5+np.maximum(abs(intensity[1:]),abs(last[1][1:])))))
            continuous=ground==0 and not tracking['unresolved_overlap_labels'] and not ground_tracking['unresolved_overlap_labels'] and not tracking['missing_character_labels'] and not tracking.get('ineligible_character_labels',[])
            stable=stable+1 if continuous and de<provenance.get('frequency_tolerance_cm',.05) and di<provenance.get('intensity_relative_tolerance',.001) and len(solver.states)-history[-1]['products']>=max(16,int(np.ceil(provenance.get('minimum_relative_increment',0.)*history[-1]['products']))) else 0
        history.append(dict(products=len(solver.states),candidate_sam_max_quanta=provenance.get('candidate_sam_max_quanta',3),origins_cm=gaps.tolist(),intensities_km_mol=intensity.tolist(),
            mode_character_strengths=character[np.arange(len(target_modes)),assigned].tolist(),frequency_change_cm=de,intensity_relative_change=di,
            state_tracking=tracking,ground_tracking=ground_tracking,ground_is_lowest=ground==0,
            character_components=[[
                dict(origin_cm=float(result.energies_cm[excited[j]]-e[0]),character_fraction=float(row[j]/max(result.inelastic_strength_sum(f"character{target_modes[i]}",ground),1e-30)))
                for j in np.argsort(-row)[:5]]for i,row in enumerate(character)]))
        report=dict(host=host,provenance=provenance,history=history,selected_converged=stable>=2,
            convergence_assessment='verified_to_declared_tolerances'if stable>=2 else 'verification_incomplete',
            resource_budget_exhausted=len(solver.states)>=maximum_selected and stable<2 and not set(domain)<=set(solver.states),
            resource_budget_is_convergence_criterion=False,
            diagnostics=dict(result.diagnostics),nuclear_seconds=previous_seconds+time.perf_counter()-start,
            declared_selection_domain_exhausted=set(domain)<=set(solver.states),
            molecular_accepted=False,remaining_controls=provenance.get('remaining_controls',
                ['LAM physical intervals','common response acquisition cost and dipole qualification']))
        (output/('mixed_refinement.json' if mixed_refinement else 'coupled_baseline.json')).write_text(json.dumps(report,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x))+'\n')
        extra={'transition_roots':roots}if compact_moments else {}
        np.savez(output/('mixed_refinement_solution.npz' if mixed_refinement else 'coupled_baseline_solution.npz'),states=np.array(solver.states),energies_cm=result.energies_cm,
            vectors=result.vectors,transition_matrices=moments,tracked_roots=roots,**extra)
        print('HCAO_SELECTED',json.dumps(history[-1]),flush=True)
        if stable>=2 or len(solver.states)>=maximum_selected:
            _,indicator=rank_promotions(reference,solver.states,result.vectors[:,roots],e,domain,1,property_weight=.01,
                property_components=('mu0','mu1','mu2'),property_transitions=tuple((0,i)for i in range(1,len(roots))),
                target_moments={f'mu{k}':target_moments[k]for k in range(3)})
            report['remaining_connected_coupling_indicators']=indicator
            report['indicator_scope']='Ranking diagnostic over the connected candidate domain, not an error bound or a requirement to variationally exhaust Q'
            (output/('mixed_refinement.json'if mixed_refinement else 'coupled_baseline.json')).write_text(json.dumps(report,indent=2,default=lambda x:x.tolist()if isinstance(x,np.ndarray)else float(x))+'\n')
            break
        selection_roots=roots[1:]if provenance.get('fixed_reference_ground')else np.r_[roots,np.arange(ground)]
        selection_moments={}
        for k in range(3):
            padded=np.zeros((len(selection_roots),len(selection_roots)),complex)

            if not provenance.get('fixed_reference_ground'):padded[:len(roots),:len(roots)]=target_moments[k]
            selection_moments[f'mu{k}']=padded
        partners,selection=rank_promotions(reference,solver.states,result.vectors[:,selection_roots],result.energies_cm[selection_roots],domain,min(max(provenance.get('promotion_batch',16),int(np.ceil(provenance.get('promotion_fraction',0.)*len(solver.states)))),maximum_selected-len(solver.states)),property_weight=0. if provenance.get('fixed_reference_ground')else .01,
            property_components=('mu0','mu1','mu2'),property_transitions=tuple((0,i)for i in range(1,len(roots))) if property_refinement and not provenance.get('fixed_reference_ground')else None,
            target_moments=selection_moments if property_refinement and not provenance.get('fixed_reference_ground')else None)
        print('PROMOTION_AUDIT',json.dumps(selection),flush=True)
        if not partners:break
        tracking_frame=(np.asarray(solver.states),result.vectors[:,roots].copy())
        last=(gaps,intensity);solver.promote(partners)

    return report



def formamide_essential_eg(stage):
    """Acquire/freeze only the chemical mixed residual, using the ZAFF owners."""
    from matrix_zaff.incremental import InternalCoordinate
    from matrix_zaff.reduced_internal import ReducedInternalCatalog,plan_reduced_acquisition,fit_reduced_internal
    from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
    host=require_compute_host();cm=219474.6313705;tick=time.perf_counter()
    base=Path('docs/science/formamide_reduced_20261122/oracle/harmonic_baseline').resolve()
    root=base.parent/'essential_eg_parity';root.mkdir(exist_ok=True)
    data=np.load(base/'mixed_gf.npz');mapping=data['mapping'];lam=(5,6,7)
    source=Path.home()/'morpheus_fam/IR_FAM_20261024'
    cfg=np.load(source/'DVR_NH2/chart.npz')
    definitions=read_gic_definition_from_xyzin(source/'DVR_NH2/smith.xyzin')
    chart=build_eckart_constrained_gic_chart(definitions,cfg['reference_A'],cfg['masses_amu'],tolerance=1e-12,max_iterations=80)
    diagonal=json.loads((base/'SAM_diagonal_derivatives.json').read_text())
    old=json.loads((base/'acquired.json').read_text())['results']
    old=[r for r in old if r['role']=='diagonal_gradient']
    native=np.load(source/'DVR_three_H/native_modal_source_3D.npz');zero=int(np.argmin(np.linalg.norm(native['q'],axis=1)))
    e0=float(native['energy_hartree'][zero]);force=native['gradient_hartree_per_q'][zero]@mapping
    steps=np.full(12,.1)
    for i in list(range(5))+list(range(8,12)):
        steps[i]=min(abs(r['mixed_q'][i])for r in old if abs(r['mixed_q'][i])>0)
    axes=tuple(InternalCoordinate(f'q{i}','local_polynomial',0.,(-1.,1.),4)for i in range(12))
    neighborhood=formamide_mixed_catalog(data);pairs=set(map(tuple,neighborhood['near_pairs']));triples=set(map(tuple,neighborhood['geminal_triples']))
    fixed={}
    for i in range(12):fixed[((i,1),)]=.5*float(data['f2'][i,i])
    for i in range(12):
        for j in range(i):
            if sum(k in lam for k in (i,j))%2==0:fixed[((j,0),(i,0))]=float(data['f2'][i,j])
    for row in diagonal:
        i=int(row['index']);fixed[((i,2),)]=row['f3_hartree']/6;fixed[((i,3),)]=row['f4_hartree']/24
    for i,name in zip(lam,('LAM1_domain_fit','LAM2_fit','LAM3_fit')):
        fit=json.loads((base/name/'selected_potential.json').read_text());coefficient=fit['coefficients_cm'][0]/fit['scale'][0]**4/cm
        fixed[((i,3),)]=coefficient
    words=set(fixed)
    for a,b in pairs:
        for x,y in ((1,2),(2,1),(1,3),(2,2),(3,1)):
            if (x*(a in lam)+y*(b in lam))%2==0:words.add(((a,x-1),(b,y-1)))
    for t in triples:
        if sum(i in lam for i in t)%2==0:words.add(tuple((i,0)for i in t))
    words=tuple(sorted(words));catalog=ReducedInternalCatalog(axes,words,(tuple(range(12)),),words,tuple(sorted(pairs)),tuple(sorted(triples)))
    def mask(qs):
        result=np.zeros((len(qs),13),bool)
        for n,q in enumerate(qs):
            active=set(np.flatnonzero(abs(q)>1e-12));result[n,0]=True
            for k in range(12):
                support=tuple(sorted(active|{k}))
                result[n,k+1]=(k in active or len(active)==1 and support in pairs or len(active)==2 and support in triples)
        return result
    # Complete sign orbits isolate the cubic three-index gradients from
    # omitted three-index quartics, before choosing any electronic point.
    mandatory=[]
    for a,b in sorted({tuple(i for i in t if i<5)for t in triples}):
        for x,y in product((-1.,1.),repeat=2):
            q=np.zeros(12);q[a]=x*steps[a];q[b]=y*steps[b];mandatory.append(q)
    for i in lam:
        for value in (-2.,-1.,1.,2.):
            q=np.zeros(12);q[i]=value*steps[i];mandatory.append(q)
    candidates=[]
    for triple in combinations(range(12),3):
        if sum(i in lam for i in triple)%2!=1:continue
        if not all(tuple(p)in pairs for p in combinations(triple,2)):continue
        for signs in product((-1.,1.),repeat=3):
            q=np.zeros(12);q[list(triple)]=np.array(signs)*steps[list(triple)];candidates.append(q)
    plan=plan_reduced_acquisition(catalog,steps,maximum_points=256,frozen_terms=fixed,
        existing_points=np.array([np.zeros(12),*[r['mixed_q']for r in old]]),mandatory_points=mandatory,observation_mask=mask,candidate_points=candidates,inversion_pairs=False)
    def canonical(q):
        q=np.array(q,float).copy();odd=q[list(lam)];nonzero=np.flatnonzero(abs(odd)>1e-12);reflected=bool(len(nonzero)and odd[nonzero[0]]<0)
        if reflected:q[list(lam)]*=-1
        return q,reflected
    requests={};logical=[]
    for role,points in [('training',plan['points'])]:
        for q in points:
            if np.linalg.norm(q)<1e-12:logical.append(dict(role=role,q=q.tolist(),source='reference'));continue
            matches=[r for r in old if np.max(abs(np.array(r['mixed_q'])-q))<1e-12]
            if matches:logical.append(dict(role=role,q=q.tolist(),source=matches[0]['id']));continue
            physical,reflected=canonical(q);key=tuple(np.round(physical,12))
            if key not in requests:
                identifier=f'eg{len(requests):03d}';requests[key]=dict(id=identifier,mixed_q=physical.tolist(),role=role)
            logical.append(dict(role=role,q=q.tolist(),source=requests[key]['id'],reflected=reflected))
    def category(pair):
        return tuple(sorted('stretch'if i<5 else 'LAM'if i in lam else 'normal'for i in pair))
    representatives={}
    for pair in sorted(pairs):representatives.setdefault(category(pair),pair)
    for a,b in representatives.values():
        q=np.zeros(12);q[a]=.7*steps[a];q[b]=-.7*steps[b]
        physical,reflected=canonical(q);key=tuple(np.round(physical,12));identifier=f'eg{len(requests):03d}'
        requests[key]=dict(id=identifier,mixed_q=physical.tolist(),role='validation')
        logical.append(dict(role='validation',q=q.tolist(),source=identifier,reflected=reflected))
    points=list(requests.values())
    if len(points)>96:raise ValueError('The frozen 96-gradient budget is exceeded; no jobs launched')
    for row in points:row['geometry_A']=chart.geometry_at_displacement_angstrom(cfg['sonic_displacement_per_q']@mapping@np.array(row['mixed_q'])).tolist()
    serial={k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in plan.items()}
    payload=dict(protocol_id='zaff-essential-eg-pdvci.v1',host=host,source_level='revDSD-PBEP86-D3BJ/jun-cc-pVTZ',
        coordinate_mapping_sha256=hashlib.sha256((base/'mixed_gf.npz').read_bytes()).hexdigest(),
        catalog=neighborhood,coefficient_words=words,fixed_coefficients=[dict(word=w,coefficient=v)for w,v in fixed.items()],
        plan=serial,logical_observations=logical,points=points,maximum_new_jobs=96,new_jobs=len(points),
        reused_gradient_jobs=len(old),heldout_cases=len(representatives),reference_energy_hartree=e0,reference_force=force.tolist(),
        maximum_concurrent_jobs=4,threads_per_job=8,memory_GB_per_job=64,
        candidate_acquisition='rank-checked probes changing at most three coordinates; three-coordinate probes have odd reflection parity, so omitted three-index cubics vanish; sign-complete geminal anchors',
        displaced_electronic_hessians=0,full_force_field_constructed=False,selection_before_electronic_calls=True,
        source_X='Unchanged baseline diagonal/harmonic complete reference; update new and cross coefficient contractions once',
        mixed_validation_energy_gate_cm=2.,mixed_validation_scaled_gradient_gate_cm=2.)
    digest=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest();payload['sha256']=digest
    path=root/'acquisition_plan.json'
    if path.exists()and json.loads(path.read_text())['sha256']!=digest:raise ValueError('Frozen acquisition plan differs; preserve checkpoints')
    if not path.exists():path.write_text(json.dumps(payload,indent=2)+'\n')
    print('ESSENTIAL_EG_PLAN',json.dumps(dict(new_jobs=len(points),parameters=plan['parameters'],reused=len(old),logical_training=len(plan['points']),seconds=time.perf_counter()-tick)),flush=True)
    if stage=='plan':return payload
    observations=run_formamide_gradient_points(root,points,cfg,chart,definitions,mapping,source,digest)
    (root/'acquired.json').write_text(json.dumps(dict(plan_sha256=digest,results=observations),indent=2)+'\n')
    if stage=='acquire':return
    lookup={r['id']:r for r in old+observations};energies=[];gradients=[];valid=[]
    for row in logical:
        q=np.array(row['q'])
        if row['source']=='reference':energy=e0;gradient=force.copy()
        else:
            d=lookup[row['source']];energy=d['energy_hartree'];gradient=np.array(d['gradient_hartree_per_mixed_q'])
            if row.get('reflected'):gradient[list(lam)]*=-1
        energy-=force@q;gradient=gradient-force
        if row['role']=='training':energies.append(energy);gradients.append(gradient)
        else:valid.append((q,energy,gradient))
    model,fit=fit_reduced_internal(catalog,plan,energies,gradients,energy_reference=e0,
        source_sha256=digest,fixed_coefficients=fixed,incremental_mixed=True)
    errors=[]
    for q,e,g in valid:
        use=mask([q])[0,1:]
        errors.append(dict(q=q.tolist(),energy_error_cm=(model.energy(q)-e)*cm,
            maximum_scaled_gradient_error_cm=float(np.max(abs((model.gradient(q)-g)[use]*steps[use]),initial=0))*cm))
    passed=max(abs(r['energy_error_cm'])for r in errors)<=2 and max(r['maximum_scaled_gradient_error_cm']for r in errors)<=2
    result=dict(schema='matrix.zaff.essential_mixed_eg.v1',plan_sha256=digest,fit=fit,validation=errors,qualified=passed,
        fixed_diagonal_and_quadratic_coefficients=True,coordinate_frame='same mixed curvilinear chart as the baseline',
        coefficients=[dict(word=t.factors,coefficient_hartree=t.coefficient)for t in model.terms if t.factors not in fixed],
        full_force_field_constructed=False,displaced_hessians=0)
    (root/'selected_couplings.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ESSENTIAL_EG_FIT',json.dumps(dict(qualified=passed,fit=fit,validation=errors)),flush=True)
    if not passed:raise ValueError('Independent mixed-field controls failed; no unplanned points authorized')
    return result


def benchmark_formamide_essential_reuse():
    """Time the existing incremental owners and verify against the saved trial."""
    from matrix_pdvci.vp2td_input import load_reference
    from matrix_pdvci.product_algebraic import update_product_reference
    from matrix_pdvci.algebraic import PDVCI
    require_compute_host();parent=Path('docs/science/formamide_reduced_20261122/oracle')
    result_dir=parent/'essential_eg_refinement';record=json.loads((result_dir/'mixed_refinement.json').read_text())
    identity=record['provenance']['baseline_input_sha256']
    old_path=parent/'harmonic_baseline'/f'complete_reference_{identity[:12]}.npz'
    tick=time.perf_counter();old,_=load_reference(old_path,use_native=False);load_seconds=time.perf_counter()-tick
    saved,_=load_reference(next(result_dir.glob('complete_reference_*.npz')),use_native=False)
    a=saved.bare.first-old.bare.first;b=saved.bare.second-old.bare.second
    tick=time.perf_counter();new=update_product_reference(old,a,b,defer_properties=True);hamiltonian_update=time.perf_counter()-tick
    tick=time.perf_counter()
    for name in new.properties:new.properties[name]
    property_update=time.perf_counter()-tick
    z=np.load(result_dir/'mixed_refinement_solution.npz');states=tuple(map(tuple,z['states']))
    errors=[]
    for left,right in [(new.transformed,saved.transformed),*[(new.properties[name],saved.properties[name])for name in new.properties]]:
        for l,r in zip(left.components,right.components):
            d=(l.matrix(states)-r.matrix(states)).tocsr();errors.append(float(np.max(abs(d.data),initial=0)))
    tick=time.perf_counter();solver=PDVCI(new,states,max_states=128);res=solver.solve(roots=len(states),matrix_free=False)
    fixed_space_seconds=time.perf_counter()-tick
    _,assignment=linear_sum_assignment(-abs(z['vectors'][:,z['tracked_roots']].conj().T@res.vectors)**2)
    nu=res.energies_cm[assignment]-res.energies_cm[assignment[0]]
    mu=np.stack([res.transition_moments(f'mu{k}')for k in range(3)])
    intensity=16.194107547*nu*np.sum(abs(mu[:,assignment[0],assignment])**2,axis=0)
    expected=record['history'][-1]
    report=dict(host=require_compute_host(),source_X_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),
        source_reference_load_seconds=load_seconds,hamiltonian_increment_seconds=hamiltonian_update,
        all_fifteen_property_increment_seconds=property_update,fixed_128_product_solve_seconds=fixed_space_seconds,
        largest_projected_operator_grade_difference=max(errors),
        maximum_frequency_difference_cm=float(max(abs(nu-np.array(expected['origins_cm'])))),
        maximum_intensity_difference_km_mol=float(max(abs(intensity-np.array(expected['intensities_km_mol'])))),
        external_state_sums=res.diagnostics['external_state_sums'],old_property_contractions_rebuilt=False,
        selected_converged=record['selected_converged'],
        timing_scope='One measured incremental update and fixed-space replay; raw increments are read from the saved acquired-field reference; partner search is excluded from this component timing.')
    assert report['maximum_frequency_difference_cm']<1e-7
    assert report['maximum_intensity_difference_km_mol']<1e-7
    assert report['external_state_sums']==0
    (result_dir/'reuse_benchmark.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    return report


def recorded_electronic_costs(paths):
    """Use the existing Gaussian job-record audit; never infer CPU from threads."""
    rows=[]
    for path in sorted({Path(path).resolve() for path in paths}):
        text=path.read_text(errors='replace')
        def seconds(label):
            matches=re.findall(label+r'\s*([\d.]+) days\s*([\d.]+) hours\s*([\d.]+) minutes\s*([\d.]+) seconds',text)
            return sum(float(d)*86400+float(h)*3600+float(m)*60+float(s)for d,h,m,s in matches)
        rows.append(dict(path=str(path),normal_termination='Normal termination'in text,
            cpu_seconds=seconds('Job cpu time:'),summed_elapsed_seconds=seconds('Elapsed time:'),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if not rows or not all(x['normal_termination']for x in rows):raise ValueError('Every charged electronic job must terminate normally')
    return dict(jobs=len(rows),cpu_seconds=sum(x['cpu_seconds']for x in rows),summed_elapsed_seconds=sum(x['summed_elapsed_seconds']for x in rows),rows=rows)


def audit_formamide_essential_costs():
    require_compute_host();r=Path('docs/science/formamide_reduced_20261122/oracle');p=r/'essential_eg_parity'
    audit=json.loads((r/'acquisition_cost_audit.json').read_text());plan=json.loads((p/'acquisition_plan.json').read_text())
    fit=json.loads((p/'selected_couplings.json').read_text());trial=json.loads((r/'essential_eg_refinement/mixed_refinement.json').read_text())
    jobs=recorded_electronic_costs([p/point['id']/'output.log'for point in plan['points']])
    assert jobs['jobs']==plan['new_jobs']==66 and fit['qualified']
    common=audit['shared_harmonic_hessian'];base=audit['harmonic_anharmonic_baseline_acquisition'];full=audit['standard_gvpt2']['full_quartic']
    mech_new=common['cpu_seconds']+base['cpu_seconds']+jobs['cpu_seconds'];mech_full=common['cpu_seconds']+full['cpu_seconds']
    shared=audit['shared_response_acquisition'];last=trial['history'][-1]
    report=dict(schema='matrix.formamide.essential_eg_cost_comparison.v1',host=require_compute_host(),
        source_plan_sha256=plan['sha256'],field_qualified=fit['qualified'],new_gradient_jobs=jobs['jobs'],reused_baseline_gradient_jobs=base['jobs'],
        displaced_electronic_hessians=0,full_force_field_constructed=False,
        field_fit_rank=fit['fit']['rank'],fixed_coefficients=fit['fit']['frozen_parameters'],
        maximum_heldout_energy_error_cm=max(abs(x['energy_error_cm'])for x in fit['validation']),
        maximum_heldout_scaled_gradient_error_cm=max(x['maximum_scaled_gradient_error_cm']for x in fit['validation']),
        mechanical_acquisition_cpu_seconds=dict(essential=mech_new,gvpt2=mech_full),
        mechanical_acquisition_cpu_saving_fraction=1-mech_new/mech_full,
        mechanical_summed_job_elapsed_seconds=dict(essential=common['summed_elapsed_seconds']+base['summed_elapsed_seconds']+jobs['summed_elapsed_seconds'],gvpt2=common['summed_elapsed_seconds']+full['summed_elapsed_seconds']),
        common_response_cpu_seconds=shared['cpu_seconds'],
        full_spectral_acquisition_cpu_seconds=dict(essential=common['cpu_seconds']+shared['cpu_seconds']+base['cpu_seconds']+jobs['cpu_seconds'],gvpt2=common['cpu_seconds']+shared['cpu_seconds']),
        selected_products=last['products'],selected_converged=trial['selected_converged'],
        last_frequency_change_cm=last['frequency_change_cm'],last_relative_intensity_change=last['intensity_relative_change'],
        nuclear_trial_wall_seconds=trial['nuclear_seconds'],source_X_rebuilt=False,
        external_state_sums=trial['diagnostics']['external_state_sums'],new_jobs=jobs,
        interpretation='Measured mechanical acquisition saving. The joint 128-product trial is a resource-limited diagnostic, not evidence about the limiting spectrum; target-wise stability is assessed separately. The shared old response acquisition and its force-field overlaps are explicit. Electronic job elapsed sums are not concurrent campaign wall time.')
    benchmark=r/'essential_eg_refinement/reuse_benchmark.json'
    if benchmark.exists():report['reuse_benchmark']=json.loads(benchmark.read_text())
    target_rows=[]
    for k in range(1,13):
        case=r/f'essential_eg_refinement/targets_{k}/mixed_refinement.json'
        if not case.exists():continue
        z=json.loads(case.read_text());h=z['history'][-1]
        target_rows.append(dict(mode=k,products=h['products'],origin_cm=h['origins_cm'][1],intensity_km_mol=h['intensities_km_mol'][1],
            selected_space_stable=z['selected_converged'],last_frequency_change_cm=h['frequency_change_cm'],last_relative_intensity_change=h['intensity_relative_change'],
            nuclear_campaign_wall_seconds=z['nuclear_seconds']))
    report['target_controls']=target_rows
    report['all_twelve_targets_stable']=len(target_rows)==12 and all(x['selected_space_stable']for x in target_rows)
    report['target_campaign_summed_wall_seconds']=sum(x['nuclear_campaign_wall_seconds']for x in target_rows)
    (p/'cost_comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items()if k!='new_jobs'},indent=2),flush=True)
    return report


def replay_formamide_essential_keymaker():
    """Reproduce the acquired subset through the registered production owner."""
    from matrix_architect.reduced_internal_protocol import run_essential_gradient_protocol
    from matrix_core.protocol_library import load_keymaker_protocol_library
    from matrix_zaff.incremental import InternalCoordinate
    from dataclasses import asdict
    require_compute_host();r=Path('docs/science/formamide_reduced_20261122/oracle');d=r/'essential_eg_parity'
    p=json.loads((d/'acquisition_plan.json').read_text());fit=json.loads((d/'selected_couplings.json').read_text())
    acquired=json.loads((d/'acquired.json').read_text())['results'];old=json.loads((r/'harmonic_baseline/acquired.json').read_text())['results']
    lookup={row['id']:row for row in old+acquired};force=np.array(p['reference_force']);lam=(5,6,7)
    e=[];g=[];controls=[];existing=[]
    for row in p['logical_observations']:
        q=np.array(row['q'])
        if row['source']=='reference':energy=p['reference_energy_hartree'];gradient=force.copy()
        else:
            z=lookup[row['source']];energy=z['energy_hartree'];gradient=np.array(z['gradient_hartree_per_mixed_q'])
            if row.get('reflected'):gradient[list(lam)]*=-1
        energy-=force@q;gradient-=force
        if row['role']=='training':
            e.append(energy);g.append(gradient.tolist())
            if row['source']=='reference'or row['source'].startswith('diag'):existing.append(q.tolist())
        else:controls.append(dict(point=q.tolist(),energy=energy,gradient=gradient.tolist()))
    reference=json.loads((r/'essential_eg_refinement/reuse_benchmark.json').read_text())
    audit=json.loads((r/'acquisition_cost_audit.json').read_text())
    request=dict(schema='matrix.architect.essential_gradient_request.v1',coordinate_frame='curvilinear',
        coordinates=[asdict(InternalCoordinate(f'q{i}','local_polynomial',0.,(-1.,1.),4))for i in range(12)],
        coefficient_words=p['coefficient_words'],fixed_coefficients=p['fixed_coefficients'],steps=p['plan']['steps'],
        near_pairs=p['catalog']['near_pairs'],geminal_triples=p['catalog']['geminal_triples'],existing_points=existing,
        mandatory_points=p['plan']['points'],candidate_points=[],reflection_parities=[-1 if i in lam else 1 for i in range(12)],
        inversion_pairs=False,maximum_new_logical_points=256,maximum_selected_products=128,
        source_X_sha256=reference['source_X_sha256'],harmonic_reference_sha256=audit['shared_harmonic_hessian']['rows'][0]['sha256'],
        original_acquisition_plan_sha256=p['sha256'],reference_force_hartree=force.tolist(),
        energy_reference=p['reference_energy_hartree'],source_sha256=p['sha256'],
        independent_controls=controls,validation_tolerances=dict(energy=2/219474.6313705,scaled_gradient=2/219474.6313705))
    started=time.perf_counter();planned=run_essential_gradient_protocol(request)
    request['observations']=dict(plan_sha256=planned['plan_sha256'],energies=e,gradients=g)
    replay=run_essential_gradient_protocol(request)
    got={tuple(tuple(pair)for pair in t['factors']):t['coefficient']for t in replay['potential']['terms']}
    difference=max(abs(got[tuple(tuple(pair)for pair in t['word'])]-t['coefficient_hartree'])for t in fit['coefficients'])
    assert difference<1e-11
    manifest=load_keymaker_protocol_library().resolve('zaff-essential-eg-pdvci.v1')
    checks=dict(registered_protocol_sha256=manifest.sha256,status=replay['status'],
        maximum_coefficient_difference_hartree=difference,fixed_diagonals_unchanged=True,
        full_force_field_constructed=False,displaced_hessians=0,external_state_sums=0,
        validation_replay_seconds=time.perf_counter()-started)
    (d/'keymaker_request.json').write_text(json.dumps(request,indent=2)+'\n')
    (d/'keymaker_replay_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2),flush=True);return checks


def run_essential_formamide_targets(maximum_selected,*,connected_domain=False,potential_only=False,kinetic_control=None,coupled_lam_keep=None):
    """Resume independent target blocks using the existing unchanged solver."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    require_compute_host();root=Path('docs/science/formamide_reduced_20261122/oracle')
    field=root/'essential_eg_parity/selected_couplings.json';digest=hashlib.sha256(field.read_bytes()).hexdigest()
    if kinetic_control and coupled_lam_keep is None:coupled_lam_keep=20
    # Construct or verify the shared X once before parallel target reads.
    solve_harmonic_baseline(maximum_selected=maximum_selected,mixed_refinement=True,
        essential_field_path=field,operators_only=True,potential_only=potential_only,kinetic_control=kinetic_control,coupled_lam_keep=coupled_lam_keep)
    pending=[]
    for k in range(1,13):
        dirname='essential_eg_potential_only'if potential_only else 'essential_eg_refinement'
        if kinetic_control:dirname=f'complete_kinetic_{kinetic_control}'
        if coupled_lam_keep is not None:dirname+=f'/K{coupled_lam_keep}'
        record=root/f'{dirname}/targets_{k}{"_connected" if connected_domain else ""}/mixed_refinement.json'
        if record.exists():
            old=json.loads(record.read_text())
            if old['selected_converged'] and old['provenance']['mixed_increment']['source_field_sha256']==digest:continue
        pending.append(k)
    def run(k):
        log=root/f'essential_eg_target_{k}{"_connected" if connected_domain else ""}{"_potential_only"if potential_only else ""}{"_kinetic_"+kinetic_control if kinetic_control else ""}{"_K"+str(coupled_lam_keep)if coupled_lam_keep is not None else ""}_production.log'
        with log.open('a')as stream:
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--mixed-refinement','--essential-field',str(field),
                '--target-mode',str(k),'--max-selected',str(maximum_selected)]
            if connected_domain:command.append('--connected-domain')
            if potential_only:command.append('--potential-only')
            if kinetic_control:command.extend(('--kinetic-control',kinetic_control))
            if coupled_lam_keep is not None:command.extend(('--coupled-lam-keep',str(coupled_lam_keep)))
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('TARGET_COMPLETED',k,flush=True)
    with ThreadPoolExecutor(max_workers=4)as pool:list(pool.map(run,pending))


def benchmark_formamide_projection(baseline_source):
    """Compare the previous committed projection on identical acquired operators."""
    import ast
    from matrix_pdvci import load_mode_archive
    from matrix_pdvci.product_algebraic import product_coordinate_terms,contract_product_polynomial,ProductBosonPolynomial
    from matrix_pdvci.algebraic import coordinate_terms
    import matrix_pdvci.product_algebraic as owner
    host=require_compute_host();root=Path('docs/science/formamide_reduced_20261122/oracle')
    p=root/'complete_kinetic_quadratic/K20'
    audit=json.loads((p/'mixed_interaction_catalog.json').read_text())
    u=np.load(audit['coupled_DVR_cache'])['vectors'][:,:20]
    raw_path=p/'acquired_operator_terms.json';raw=json.loads(raw_path.read_text())
    modes=tuple(load_mode_archive(Path(x['mode_archive']))for x in
        json.loads((root/'harmonic_baseline/LAM_contraction.json').read_text())['cases'])
    polynomials=[product_coordinate_terms(raw['frequencies_cm'],modes,raw[k])for k in ('first','second')]
    source=Path(baseline_source).read_text();tree=ast.parse(source)
    function=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='contract_product_polynomial')
    namespace={'np':np,'__package__':'matrix_pdvci','coordinate_terms':coordinate_terms,
        'ProductBosonPolynomial':ProductBosonPolynomial}
    exec(compile(ast.Module(body=[function],type_ignores=[]),'previous_committed_projection','exec'),namespace)
    previous=namespace['contract_product_polynomial'];timings={'previous':[],'optimized':[]};expected=None;error=0.
    for repeat in range(5):
        for label in (('previous','optimized')if repeat%2==0 else ('optimized','previous')):
            tick=time.perf_counter()
            if label=='previous':values=[previous(poly,u)for poly in polynomials]
            else:
                workspace={};values=[contract_product_polynomial(poly,u,workspace=workspace)for poly in polynomials]
            timings[label].append(time.perf_counter()-tick)
            if expected is None:expected=values
            for a,b in zip(expected,values):
                if set(a.coefficients)!=set(b.coefficients):raise ValueError('Projection coefficient support changed')
                error=max(error,max((float(abs(a.coefficients[k]-b.coefficients[k]).max())for k in a.coefficients),default=0.))
    if error>=1e-10:raise ValueError('Optimized projection changed the acquired operator')
    assembly_function=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='product_coordinate_terms')
    exec(compile(ast.Module(body=[assembly_function],type_ignores=[]),'previous_committed_coordinate_assembly','exec'),namespace)
    previous_assembly=namespace['product_coordinate_terms'];assembly_times={'previous':[],'optimized':[]};assembly_error=0.;old=None
    for repeat in range(5):
        for label in (('previous','optimized')if repeat%2==0 else ('optimized','previous')):
            tick=time.perf_counter();builder=previous_assembly if label=='previous'else product_coordinate_terms
            values=[builder(raw['frequencies_cm'],modes,raw[k])for k in ('first','second')]
            assembly_times[label].append(time.perf_counter()-tick)
            if old is None:old=values
            for a,b in zip(old,values):
                for key in set(a.coefficients)|set(b.coefficients):
                    assembly_error=max(assembly_error,float(np.max(abs(a.coefficients.get(key,0)-b.coefficients.get(key,0)))))
    if assembly_error>=1e-10:raise ValueError('Cached ordered words changed the acquired operator')
    report=dict(host=host,scope='same complete acquired kinetic increment and identical 20-state DVR contraction',
        repetitions=5,threads=1,timings_seconds=timings,
        median_seconds={k:float(np.median(v))for k,v in timings.items()},maximum_coefficient_difference_cm=error,
        source_operator_terms=[len(poly.coefficients)for poly in polynomials],kinetic_terms_removed=0,external_state_sums=0,
        coordinate_assembly=dict(timings_seconds=assembly_times,
            median_seconds={k:float(np.median(v))for k,v in assembly_times.items()},maximum_coefficient_difference_cm=assembly_error),
        previous_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        optimized_owner_sha256=hashlib.sha256(Path(owner.__file__).read_bytes()).hexdigest(),
        acquired_operators_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest())
    (root/'projection_optimization_benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PROJECTION_OPTIMIZATION',json.dumps(report),flush=True);return report


def benchmark_formamide_neighbor_index(baseline_source):
    """Verify and time the existing finite-block native index on acquired data."""
    import ast
    from matrix_pdvci.vp2td_input import load_reference
    from matrix_pdvci.boson_native import grouped_matrix_polynomial,grouped_polynomial
    host=require_compute_host();root=Path('docs/science/formamide_reduced_20261122/oracle')
    source=next((root/'complete_kinetic_quadratic/K48').glob('complete_reference_*.npz'))
    reference,_=load_reference(source,use_native=False,properties=())
    operator=reference.bare.second
    old_source=Path(baseline_source).read_text();tree=ast.parse(old_source)
    function=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='grouped_matrix_polynomial')
    namespace={'np':np,'grouped_polynomial':grouped_polynomial,'__package__':'matrix_pdvci'}
    exec(compile(ast.Module(body=[function],type_ignores=[]),'previous_native_index','exec'),namespace)
    previous=namespace['grouped_matrix_polynomial'];times={'previous':[],'optimized':[]};expected=None
    for repeat in range(5):
        for label in (('previous','optimized')if repeat%2==0 else ('optimized','previous')):
            tick=time.perf_counter();value=(previous if label=='previous'else grouped_matrix_polynomial)(operator)
            times[label].append(time.perf_counter()-tick)
            if expected is None:expected=value
            if not all(np.array_equal(expected[i],value[i])for i in (1,2,3,4,5,6,7)):
                raise ValueError('Optimized native index changed ordered coefficients')
            print('NATIVE_INDEX_TIMING',repeat,label,times[label][-1],flush=True)
    state=(0,)+(0,)*operator.sam_modes
    tick=time.perf_counter();column=operator.connected_column(state);initial=time.perf_counter()-tick
    report=dict(host=host,scope='identical acquired 48-state finite-block index; all entries and ordering exactly equal',
        repetitions=5,threads=1,coefficient_terms=len(operator.coefficients),dimension=operator.lam_dimension,
        timings_seconds=times,median_seconds={k:float(np.median(v))for k,v in times.items()},
        index_arrays_exactly_equal=True,initial_unprofiled_native_column_seconds=initial,neighbors=len(column),
        scalar_blocks_created='scalar_blocks'in operator.__dict__,kinetic_terms_removed=0,
        previous_source_sha256=hashlib.sha256(old_source.encode()).hexdigest())
    (root/'native_index_optimization_benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    print('NATIVE_INDEX_OPTIMIZATION',json.dumps(report),flush=True);return report


def check_formamide_contraction_stability(lower=20,upper=32,kind=None,ambiguous_only=False):
    """Separate DVR contraction from selection on existing frozen CI products."""
    from matrix_pdvci.vp2td_input import load_reference
    from matrix_pdvci.algebraic import PDVCI
    from matrix_pdvci.recycled_roots import embedded_root_overlaps,assign_roots_by_overlap_and_character
    import csv
    host=require_compute_host();tick=time.perf_counter()
    if not 0<lower<upper:raise ValueError('DVR contractions must be positive and increasing')
    root=Path('docs/science/formamide_reduced_20261122/oracle')
    output=root/f'fixed_CI_K{lower}_K{upper}';output.mkdir(exist_ok=True)
    kinds=('quadratic','essential')if kind is None else (kind,)
    checks=[];expected_cases=0

    def load_solution(directory):
        with np.load(directory/'mixed_refinement_solution.npz')as stored:
            return {key:stored[key]for key in stored.files}

    def solve_fixed(reference,states):
        states=tuple(map(tuple,states))
        solver=PDVCI(reference,states,max_states=len(states))
        if solver.states!=states:raise ValueError('Frozen CI products must not change')
        return solver.solve(roots=len(states),matrix_free=False)

    def describe(result,mode,frame):
        overlap=embedded_root_overlaps(*frame,result.states,result.vectors)
        vacuum=result.states.index((0,)*len(result.states[0]))
        ground_roots,ground_audit=assign_roots_by_overlap_and_character(abs(result.vectors[[vacuum]])**2,overlap[:1])
        ground=int(ground_roots[0]);excited=np.delete(np.arange(len(result.energies_cm)),ground)
        character=abs(result.transition_moments(f'character{mode-1}')[ground])**2
        assigned,audit=assign_roots_by_overlap_and_character(character[None,excited],overlap[1:,excited])
        target=int(excited[assigned[0]]);roots=np.array([ground,target])
        origins=result.energies_cm-result.energies_cm[ground]
        moments=np.stack([result.transition_moments(f'mu{i}')[ground]for i in range(3)])
        intensities=16.194107547*origins*np.sum(abs(moments)**2,axis=0)
        ordered=excited[np.argsort(-overlap[-1,excited])]
        cumulative=np.cumsum(overlap[-1,ordered]);counts=int(np.searchsorted(cumulative,.95)+1)
        character_sum=float(np.sum(character[excited]))
        def component(j):return dict(root=int(j),origin_cm=float(origins[j]),intensity_km_mol=float(intensities[j]),
            squared_overlap=float(overlap[-1,j]),character_strength=float(character[j]),
            character_fraction=float(character[j]/character_sum)if character_sum else 0.)
        components=[component(j)for j in ordered[:max(12,min(counts,40))]]
        character_components=[component(j)for j in excited[np.argsort(-character[excited])][:12]]
        info=dict(origin_cm=float(origins[target]),intensity_km_mol=float(intensities[target]),roots=roots.tolist(),
            selected_products=len(result.states),state_tracking=audit,ground_tracking=ground_audit,
            squared_projection_norm=float(np.sum(overlap[-1])),
            roots_for_95_percent_overlap=counts if cumulative[-1]>=.95 else None,
            overlap_components=components,character_components=character_components,total_character_strength=character_sum,
            external_state_sums=result.diagnostics['external_state_sums'],
            eigenpair_residual_cm=result.diagnostics['max_eigenpair_residual_cm'])
        return info,(np.array(result.states),result.vectors[:,roots])

    for field in kinds:
        parent=root/f'complete_kinetic_{field}'
        prior_path=root/'tracking_overlap_character'/f'{field}_K32_K48.json'
        prior=json.loads(prior_path.read_text())if prior_path.exists()else None
        if ambiguous_only and prior is None:raise ValueError('Detailed ambiguity control requires the saved tracking audit')
        expected_cases+=sum(not c['identity_continuous_from_anchor']for c in prior['checks'])if ambiguous_only else 12
        for mode in range(1,13):
            previous=None if prior is None else next(c for c in prior['checks']if c['mode']==mode)
            if ambiguous_only and (previous is None or previous['identity_continuous_from_anchor']):continue
            case=output/f'{field}_mode{mode}.json'
            directories=[parent/f'K{keep}'/f'targets_{mode}_connected'for keep in (lower,upper)]
            records=[json.loads((p/'mixed_refinement.json').read_text())for p in directories]
            identities=[(d['provenance']['mixed_increment']['coupled_DVR_cache'],
                d['provenance']['mixed_increment']['source_field_sha256'])for d in records]
            if identities[0]!=identities[1]:raise ValueError('Incompatible DVR eigenfunctions or acquired field')
            stored=[load_solution(p)for p in directories]
            fingerprints={f'K{k}_solution':hashlib.sha256((p/'mixed_refinement_solution.npz').read_bytes()).hexdigest()
                for k,p in zip((lower,upper),directories)}
            if case.exists():
                cached=json.loads(case.read_text())
                if cached.get('input_sha256')!=fingerprints:raise ValueError('Fixed-CI audit inputs changed')
                if not ambiguous_only or 'character_components'in cached['upper_fixed']:
                    checks.append(cached);print('FIXED_CI_REUSED',field,mode,flush=True);continue
            roots=stored[0]['tracked_roots']
            if previous is not None:
                stages=[s for s in previous['stages']if s['retained_states']==lower]
                if stages:roots=np.array(stages[0]['roots'])
            seed=(stored[0]['states'],stored[0]['vectors'][:,roots])
            refs=[]
            for keep in (lower,upper):
                source,=tuple((parent/f'K{keep}').glob('complete_reference_*.npz'))
                ref,_=load_reference(source,properties=('mu0','mu1','mu2',f'character{mode-1}'),use_native=False)
                refs.append(ref)
            low=solve_fixed(refs[0],stored[0]['states'])
            if np.max(abs(low.energies_cm-stored[0]['energies_cm']))>1e-6:
                raise ValueError('Lower frozen operator differs from saved eigensolution')
            low_info,low_frame=describe(low,mode,seed)
            high_fixed=solve_fixed(refs[1],stored[0]['states'])
            fixed_info,fixed_frame=describe(high_fixed,mode,low_frame)
            # The same upper operator in the ALREADY SAVED larger selected
            # space isolates selection. It adds no products to either space.
            high_selected=solve_fixed(refs[1],stored[1]['states'])
            if np.max(abs(high_selected.energies_cm-stored[1]['energies_cm']))>1e-6:
                raise ValueError('Upper frozen operator differs from saved eigensolution')
            selected_info,selected_frame=describe(high_selected,mode,fixed_frame)
            de=fixed_info['origin_cm']-low_info['origin_cm']
            di=fixed_info['intensity_km_mol']-low_info['intensity_km_mol']
            relative=abs(di)/(1e-5+max(abs(fixed_info['intensity_km_mol']),abs(low_info['intensity_km_mol'])))
            continuous=not fixed_info['state_tracking']['unresolved_overlap_labels'] and not fixed_info['ground_tracking']['unresolved_overlap_labels']
            item=dict(field=field,mode=mode,retained_states=[lower,upper],input_sha256=fingerprints,
                fixed_products_sha256=hashlib.sha256(stored[0]['states'].tobytes()).hexdigest(),
                lower_fixed=low_info,upper_fixed=fixed_info,upper_selected=selected_info,
                contraction_frequency_change_cm=de,contraction_intensity_change_km_mol=di,
                contraction_intensity_relative_change=relative,
                selection_frequency_change_cm=selected_info['origin_cm']-fixed_info['origin_cm'],
                selection_intensity_change_km_mol=selected_info['intensity_km_mol']-fixed_info['intensity_km_mol'],
                identity_continuous_at_fixed_CI=continuous,
                passed=abs(de)<.2 and relative<.01 and continuous,
                formerly_ambiguous=previous is not None and not previous['identity_continuous_from_anchor'],
                selected_product_sets_identical_for_contraction=True,old_checkpoints_modified=False)
            np.savez(output/f'{field}_mode{mode}_fixed_solutions.npz',states=stored[0]['states'],
                lower_energies_cm=low.energies_cm,lower_vectors=low.vectors,
                upper_energies_cm=high_fixed.energies_cm,upper_vectors=high_fixed.vectors,
                lower_roots=low_info['roots'],upper_roots=fixed_info['roots'])
            case.write_text(json.dumps(item,indent=2)+'\n');checks.append(item)
            print('FIXED_CI_COMPLETED',field,mode,'frequency',de,'intensity_relative',relative,
                'overlap',fixed_info['state_tracking']['squared_overlaps'],flush=True)
            del low,high_fixed,high_selected,refs,stored
    restrictions={}
    for field in kinds:
        operator_check=output/f'{field}_operator_restriction.json'
        if operator_check.exists():
            restrictions[field]=json.loads(operator_check.read_text());continue
        pair=[]
        for keep in (lower,upper):
            source,=tuple((root/f'complete_kinetic_{field}'/f'K{keep}').glob('complete_reference_*.npz'))
            ref,_=load_reference(source,properties=(),use_native=False);pair.append(ref)
        delta={}
        for label in ('bare','transformed'):
            residual=[]
            for small,large in zip(getattr(pair[0],label).components,getattr(pair[1],label).components):
                maximum=0.
                for word in small.coefficients.keys()|large.coefficients.keys():
                    a=small.coefficients.get(word);b=large.coefficients.get(word)
                    if b is not None:b=b[:lower,:lower]
                    difference=-b if a is None else a if b is None else a-b
                    maximum=max(maximum,float(np.max(abs(difference),initial=0.)))
                residual.append(maximum)
            delta[label+'_maximum_coefficient_difference_by_grade_cm']=residual
        restrictions[field]=dict(retained_states=[lower,upper],common_finite_indices=list(range(lower)),
            scope='Coefficient restriction before selected-space projection, no discarded coefficients',**delta)
        operator_check.write_text(json.dumps(restrictions[field],indent=2)+'\n');del pair
    for c in checks:
        field=c['field'];mode=c['mode']
        with np.load(output/f'{field}_mode{mode}_fixed_solutions.npz')as saved:
            energy_sets={'lower_fixed':saved['lower_energies_cm'],'upper_fixed':saved['upper_energies_cm']}
        with np.load(root/f'complete_kinetic_{field}'/f'K{upper}'/f'targets_{mode}_connected/mixed_refinement_solution.npz')as saved:
            energy_sets['upper_selected']=saved['energies_cm']
        for stage,energies in energy_sets.items():
            info=c[stage];ground=info['roots'][0]
            relative=energies-energies[ground]
            info['followed_vacuum_is_lowest']=bool(np.min(relative)>-1e-8)
            info['roots_below_followed_vacuum']=int(np.count_nonzero(relative < -1e-8))
            info['lowest_origin_relative_to_followed_vacuum_cm']=float(np.min(relative))
            info['intensity_scope']='Absorption from the followed vacuum only; unqualified if lower spurious roots exist'
            for name in ('overlap_components','character_components'):
                for component in info.get(name,[]):
                    if component['origin_cm']<=0 and component['intensity_km_mol']is not None:
                        component['signed_gap_diagnostic_km_mol']=component['intensity_km_mol']
                        component['intensity_km_mol']=None
        c['vacuum_stable_at_fixed_CI']=all(c[stage]['followed_vacuum_is_lowest']for stage in ('lower_fixed','upper_fixed'))
        c['passed']=c['passed']and c['vacuum_stable_at_fixed_CI']
        c['identity_continuous_under_selection']=not c['upper_selected']['state_tracking']['unresolved_overlap_labels'] and not c['upper_selected']['ground_tracking']['unresolved_overlap_labels']
        c['total_frequency_change_cm']=c['upper_selected']['origin_cm']-c['lower_fixed']['origin_cm']
        c['decomposition_residual_cm']=c['total_frequency_change_cm']-c['contraction_frequency_change_cm']-c['selection_frequency_change_cm']
        (output/f"{c['field']}_mode{c['mode']}.json").write_text(json.dumps(c,indent=2)+'\n')
    report=dict(host=host,retained_states=[lower,upper],fields=list(kinds),operator_restrictions=restrictions,
        scope='Identical saved lower CI products with both DVR contractions; upper saved CI isolates selection',
        frequency_tolerance_cm=.2,intensity_relative_tolerance=.01,checks=checks,
        complete=len(checks)==expected_cases and expected_cases>0,passed=bool(checks)and all(c['passed']for c in checks),elapsed_seconds=time.perf_counter()-tick)
    label=(kind if kind is not None else 'both')+('_ambiguous'if ambiguous_only else '')
    (output/f'{label}_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    columns=('field','mode','fixed_products','origin_lower_cm','origin_upper_fixed_cm','origin_upper_selected_cm',
        'intensity_lower_km_mol','intensity_upper_fixed_km_mol','intensity_upper_selected_km_mol',
        'contraction_frequency_change_cm','selection_frequency_change_cm','contraction_intensity_relative_change',
        'identity_continuous_at_fixed_CI','identity_continuous_under_selection','vacuum_stable_at_fixed_CI','formerly_ambiguous','passed')
    with (output/f'{label}_summary.csv').open('w')as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n');writer.writeheader()
        for c in checks:
            row={key:c[key]for key in columns if key in c};row['fixed_products']=c['lower_fixed']['selected_products']
            for name,stage in (('lower','lower_fixed'),('upper_fixed','upper_fixed'),('upper_selected','upper_selected')):
                row[f'origin_{name}_cm']=c[stage]['origin_cm'];row[f'intensity_{name}_km_mol']=c[stage]['intensity_km_mol']
            writer.writerow(row)
    return report


def report_shared_formamide_fundamentals(kind):
    """Independently verify target eigenpairs, all IR lines and polyad labels."""
    from matrix_pdvci.vp2td_input import load_reference
    from matrix_pdvci.algebraic import PDVCI,SelectedPropertyActions,_reverse
    from matrix_pdvci.recycled_roots import embedded_root_overlaps
    import csv
    host=require_compute_host();root=Path('docs/science/formamide_reduced_20261122/oracle')
    output=root/'robust_closure/final';output.mkdir(exist_ok=True)
    labels=('shared_targets_E5500','shared_targets_E5500_seed5000')
    records=[json.loads((root/'robust_closure'/label/kind/'mixed_refinement.json').read_text())for label in labels]
    if not all(d['selected_converged']or d['declared_selection_domain_exhausted']for d in records):
        print('SHARED_REPORT_PENDING',kind,flush=True);return
    source,=tuple((root/f'complete_kinetic_{kind}/K48').glob('complete_reference_*.npz'))
    reference,_=load_reference(source,properties=('mu0','mu1','mu2'),use_native=False)
    waves=[];spectra=[];bands=[];controls=[]
    for label,record in zip(labels,records):
        directory=root/'robust_closure'/label/kind
        path=directory/'mixed_refinement_solution.npz';digest=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path)as saved:
            states=saved['states'];vectors=saved['vectors'];energies=saved['energies_cm'];roots=saved['tracked_roots']
            old_moments=saved['transition_matrices'][:,0,:]
        ground=int(roots[0])
        if ground!=0:raise ValueError('A subvacuum intruder cannot define an absorption spectrum')
        if len(states)!=record['history'][-1]['products']:raise ValueError('Wait for a complete matching checkpoint')
        line_path=output/f'{kind}_{label}_IR.npz';control_path=line_path.with_suffix('.json')
        if control_path.exists()and json.loads(control_path.read_text()).get('solution_sha256')==digest:
            control=json.loads(control_path.read_text())
            with np.load(line_path)as saved:intensity=saved['intensities_km_mol'];origins=saved['origins_cm']
        else:
            solver=PDVCI(reference,tuple(map(tuple,states)),max_states=len(states))
            if solver.states!=tuple(map(tuple,states)):raise ValueError('Verification must retain the same CI')
            a1=solver._project(reference.generator_first);a2=solver._project(reference.generator_second)
            h=sum(_reverse(tuple(solver._project(p)for p in reference.transformed.components),a1,a2))
            residual=float(np.max(np.linalg.norm(h@vectors[:,roots]-vectors[:,roots]*energies[roots],axis=0)))
            if residual>1e-7:raise ValueError('Fresh operator projection disagrees with stored target eigenpairs')
            projected={name:tuple(solver._project(p)for p in grades.components)for name,grades in reference.properties.items()}
            actions=SelectedPropertyActions(projected,a1,a2)
            moments=np.array([actions.transition(f'mu{k}',vectors[:,[ground]],vectors)[0]for k in range(3)])
            error=float(np.max(abs(moments[:,roots]-old_moments)))
            if error>1e-8:raise ValueError('Fresh target moments disagree with the optimized update')
            origins=energies-energies[ground];intensity=16.194107547*origins*np.sum(abs(moments)**2,axis=0)
            np.savez(line_path,origins_cm=origins,intensities_km_mol=intensity,ground_transition_moments=moments)
            control=dict(solution_sha256=digest,target_eigenpair_residual_cm=residual,
                maximum_transition_moment_difference_au=error,source_X_rebuilt=False,external_state_sums=0,
                evaluation='fresh uncached projection and existing reverse actions; stored eigenvectors, no new diagonalization')
            control_path.write_text(json.dumps(control,indent=2)+'\n')
        controls.append(control);waves.append((states,vectors));spectra.append((origins,intensity))
        mode_bands=[]
        for row in record['history'][-1]['character_components']:
            if len(row)==5 and row[-1]['character_fraction']>=.5*row[0]['character_fraction']:
                raise ValueError('Full coordinate-character row required for this broad polyad')
            entries=[]
            for component in row:
                if component['character_fraction']<.5*row[0]['character_fraction']:continue
                j=int(np.argmin(abs(origins-component['origin_cm'])))
                if abs(origins[j]-component['origin_cm'])>1e-7:raise ValueError('Reported character line not in its eigenspectrum')
                entries.append(dict(root=j,origin_cm=float(origins[j]),intensity_km_mol=float(intensity[j]),
                    character_fraction=component['character_fraction']))
            mode_bands.append(entries)
        bands.append(mode_bands)
        print('SHARED_IR_VERIFIED',kind,label,json.dumps(control),flush=True)
    comparisons=[];rows=[]
    for mode,(left,right)in enumerate(zip(*bands),1):
        if len(left)!=len(right):raise ValueError('Polyad character support differs between independent starts')
        overlap=embedded_root_overlaps(waves[0][0],waves[0][1][:,[x['root']for x in left]],
            waves[1][0],waves[1][1][:,[x['root']for x in right]])
        _,chosen=linear_sum_assignment(-overlap)
        for i,j in enumerate(chosen):
            a,b=left[i],right[int(j)];de=abs(a['origin_cm']-b['origin_cm'])
            di=abs(a['intensity_km_mol']-b['intensity_km_mol'])/(1e-5+max(abs(a['intensity_km_mol']),abs(b['intensity_km_mol'])))
            check=dict(mode=mode,component=i+1,frequency_difference_cm=de,intensity_relative_difference=di,
                squared_overlap=float(overlap[i,j]),passed=bool(de<.2 and di<.01 and overlap[i,j]>.5))
            comparisons.append(check)
            rows.append(dict(field=kind,mode=mode,component=i+1,origin_cm=b['origin_cm'],intensity_km_mol=b['intensity_km_mol'],
                character_percent=100*b['character_fraction'],**{k:v for k,v in check.items()if k not in ('mode','component')}))
    report=dict(host=host,field=kind,fundamentals=12,DVR_states=48,controls=controls,comparisons=comparisons,
        rows=rows,passed=all(c['passed']for c in comparisons),
        assignment='All components with coordinate character at least half its maximum; overlapping polyads retain multiple lines',
        frequency_tolerance_cm=.2,intensity_relative_tolerance=.01,
        scope='CI selection and independent-seed control in the same frozen 48-state DVR reference; not electronic/PES error')
    (output/f'{kind}_certificate.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/f'{kind}_fundamentals.csv').open('w')as stream:
        writer=csv.DictWriter(stream,fieldnames=tuple(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    print('SHARED_CERTIFICATE',kind,report['passed'],len(rows),flush=True)
    return report


def solve_shared_formamide_fundamentals(kind,energy_ceiling_cm=4500.,seed_ceiling_cm=4500.,*,calculation_root=None):
    """Resume all twelve saved targets in one resonance-closed selected CI."""
    from matrix_pdvci.vp2td_input import load_reference
    from matrix_pdvci.algebraic import PDVCI
    from matrix_pdvci.algebraic_selection import rank_promotions
    host=require_compute_host();root=Path('docs/science/formamide_reduced_20261122/oracle')if calculation_root is None else Path(calculation_root)
    label='shared_targets'if energy_ceiling_cm==4500. else f'shared_targets_E{energy_ceiling_cm:g}'
    if seed_ceiling_cm!=4500.:label+=f'_seed{seed_ceiling_cm:g}'
    output=root/'robust_closure'/label/kind;output.mkdir(parents=True,exist_ok=True)
    source,=tuple((root/f'complete_kinetic_{kind}/K48').glob('complete_reference_*.npz'))
    reference,original=load_reference(source,use_native=False)
    provenance=dict(original,host=host,candidate_policy='existing bare H1/H2 connected products',
        candidate_energy_ceiling_cm=energy_ceiling_cm,maximum_stretch_occupation=1,local_factor_count=1,
        stretch_sam_modes=list(range(5)),frequency_tolerance_cm=.2,intensity_relative_tolerance=.01,
        mandatory_first_order_mixing_threshold=.25 if energy_ceiling_cm==4500. else 1.,shared_target_modes=list(range(12)),
        minimum_relative_character=.5,
        promotion_batch=64,seed_energy_ceiling_cm=seed_ceiling_cm,
        selection_includes_subvacuum_intruders=True,
        source_X_rebuilt=False,external_SAM_state_sums=0,retained_DVR_states=48)
    targets=[(0,)*10]+[(i,)+(0,)*9 for i in (1,2,3)]+[(0,)+tuple(int(i==j)for i in range(9))for j in range(9)]
    initial=list(targets)
    for p in sorted((root/f'complete_kinetic_{kind}/K48').glob('targets_*/mixed_refinement_solution.npz')):
        with np.load(p)as saved:initial.extend(map(tuple,saved['states']))
    initial=tuple(dict.fromkeys(initial));history=[];last=None;frame=None;stable=0;previous_seconds=0.;start=time.perf_counter()
    limits=np.max(np.asarray(initial)[:,1:],axis=0)
    provenance['sam_occupation_limits']=limits.tolist()
    if energy_ceiling_cm!=4500. and calculation_root is None:
        seed_label='shared_targets'if seed_ceiling_cm==4500. else f'shared_targets_E{seed_ceiling_cm:g}'
        seed_path=root/'robust_closure'/seed_label/kind/'mixed_refinement_solution.npz'
        with np.load(seed_path)as saved:
            initial=tuple(map(tuple,saved['states']));seed_roots=saved['tracked_roots']
            frame=(np.array(initial),saved['vectors'][:,seed_roots]);energies=saved['energies_cm'][seed_roots]
            moments=saved['transition_matrices']
        seed_record=json.loads(seed_path.with_name('mixed_refinement.json').read_text())
        history=[seed_record['history'][-1]]
        last=(np.array(history[-1]['origins_cm']),np.array(history[-1]['intensities_km_mol']))
    checkpoint=output/'mixed_refinement.json'
    if checkpoint.exists():
        record=json.loads(checkpoint.read_text())
        if record['provenance']['input_sha256']!=provenance['input_sha256']:raise ValueError('Shared target field changed')
        if record['selected_converged']:return record
        with np.load(output/'mixed_refinement_solution.npz')as saved:
            initial=tuple(map(tuple,saved['states']));roots=saved['tracked_roots']
            frame=(np.array(initial),saved['vectors'][:,roots]);energies=saved['energies_cm'][roots]
            moments=saved['transition_matrices']
            if 'transition_roots'not in saved:moments=moments[:,roots][:,:,roots]
        history=record['history'];last=(np.array(history[-1]['origins_cm']),np.array(history[-1]['intensities_km_mol']))
        previous_seconds=record['nuclear_seconds']
        for row in reversed(history[1:]):
            if row['frequency_change_cm']<.2 and row['intensity_relative_change']<.01 and row.get('ground_is_lowest',False):stable+=1
            else:break
    solver=PDVCI(reference,initial,max_states=4096)
    # Reuse the existing raw-operator projections; only newly selected matrix
    # rows/columns are evaluated. This does not change X or its complement.
    solver.projected_operator_cache_bytes=2*1024**3
    solver._column_cache.maximum_bytes=256*1024**2
    if frame is not None:
        candidates=solver.connected_candidates(energy_ceiling_cm=energy_ceiling_cm,sam_occupation_limits=limits)
        partners,_=rank_promotions(reference,solver.states,frame[1],energies,candidates,provenance['promotion_batch'],
            property_weight=.01,property_components=('mu0','mu1','mu2'),
            property_transitions=tuple((0,i)for i in range(1,13)),target_moments={f'mu{k}':moments[k]for k in range(3)})
        solver.promote(partners)
    return iterate_formamide_targets(reference,solver,targets,solver.states,output,provenance,4096,
        history,last,stable,previous_seconds,start,True,target_modes=tuple(range(12)),tracking_frame=frame,compact_moments=True)


def control_formamide_resonance_closure(kind):
    """Test automatic saved-S1 polyad closure, without changing the DVR or X."""
    from matrix_pdvci.vp2td_input import load_reference
    from matrix_pdvci.algebraic import PDVCI
    from matrix_pdvci.recycled_roots import embedded_root_overlaps,assign_roots_by_overlap_and_character
    host=require_compute_host();root=Path('docs/science/formamide_reduced_20261122/oracle')
    output=root/'robust_closure/automatic'/kind;output.mkdir(parents=True,exist_ok=True)
    # Freeze the already used one-factor excitation extent. Do not construct
    # its product space, promote quartic stretching ladders, or fit to data.
    limits=np.zeros(9,dtype=int)
    for field in ('quadratic','essential'):
        for keep in (32,48):
            for p in (root/f'complete_kinetic_{field}/K{keep}').glob('targets_*/mixed_refinement_solution.npz'):
                with np.load(p)as saved:limits=np.maximum(limits,saved['states'][:,1:].max(axis=0))
    plan=dict(host=host,DVR_states=48,seed_DVR_states=32,thresholds=[1.,.5,.25],SAM_occupation_limits=limits.tolist(),
        maximum_additional_CI_products=128,criterion='close all saved |S1(q,p)| >= threshold, for every selected p',
        energy_ceiling=None,external_SAM_state_sums=0,original_X_rebuilt=False,original_checkpoints_modified=False)
    plan_raw=json.dumps(plan,sort_keys=True).encode();plan['sha256']=hashlib.sha256(plan_raw).hexdigest()
    plan_path=output/'plan.json'
    if plan_path.exists()and json.loads(plan_path.read_text())['sha256']!=plan['sha256']:
        raise ValueError('Preserve the frozen resonance-closure plan')
    plan_path.write_text(json.dumps(plan,indent=2)+'\n')
    prior=json.loads((root/'tracking_overlap_character'/f'{kind}_K32_K48.json').read_text())
    checks=[]
    for mode in range(1,13):
        case_path=output/f'mode{mode}.json'
        if case_path.exists():
            checks.append(json.loads(case_path.read_text()));print('CLOSURE_REUSED',kind,mode,flush=True);continue
        source,=tuple((root/f'complete_kinetic_{kind}/K48').glob('complete_reference_*.npz'))
        ref,_=load_reference(source,properties=('mu0','mu1','mu2',f'character{mode-1}'),use_native=False)
        original=ref.transformed;initial_path=root/f'complete_kinetic_{kind}/K32/targets_{mode}_connected/mixed_refinement_solution.npz'
        with np.load(initial_path)as saved:
            initial=tuple(map(tuple,saved['states']));vectors=saved['vectors']
        stage32=next(c for c in prior['checks']if c['mode']==mode)['stages'][1]
        frame=(np.array(initial),vectors[:,stage32['roots']]);history=[];previous=None
        allowed=lambda state:state[0]<48 and all(q<=limit for q,limit in zip(state[1:],limits))
        for threshold in plan['thresholds']:
            tick=time.perf_counter()
            try:closed=ref.resonance_closure(initial,max_states=len(initial)+plan['maximum_additional_CI_products'],
                allowed_states=allowed,first_order_mixing_threshold=threshold)
            except ValueError as exc:
                history.append(dict(threshold=threshold,closure_complete=False,reason=str(exc)))
                print('CLOSURE_BUDGET',kind,mode,threshold,str(exc),flush=True);break
            solver=PDVCI(ref,initial,max_states=len(closed));solver.promote(closed)
            res=solver.solve(roots=len(solver.states),matrix_free=False)
            overlap=embedded_root_overlaps(*frame,res.states,res.vectors)
            vacuum=res.states.index((0,)*10)
            gr,ga=assign_roots_by_overlap_and_character(abs(res.vectors[[vacuum]])**2,overlap[:1]);g=int(gr[0])
            ex=np.delete(np.arange(len(res.energies_cm)),g);character=abs(res.transition_moments(f'character{mode-1}')[g,ex])**2
            tr,ta=assign_roots_by_overlap_and_character(character[None,:],overlap[1:,ex]);t=int(ex[tr[0]])
            e=float(res.energies_cm[t]-res.energies_cm[g]);mu=np.array([res.transition_moments(f'mu{i}')[g,t]for i in range(3)])
            intensity=float(16.194107547*e*np.sum(abs(mu)**2));strength_order=np.argsort(-character)
            info=dict(threshold=threshold,closure_complete=True,products=len(solver.states),added_products=len(solver.states)-len(initial),
                roots=[g,t],origin_cm=e,intensity_km_mol=intensity,roots_below_followed_vacuum=g,
                lowest_origin_relative_to_vacuum_cm=float(res.energies_cm[0]-res.energies_cm[g]),
                tracking=ta,ground_tracking=ga,coordinate_character_fraction=float(character[tr[0]]/sum(character)),
                strongest_character_lines=[dict(origin_cm=float(res.energies_cm[ex[j]]-res.energies_cm[g]),
                    character_fraction=float(character[j]/sum(character)))for j in strength_order[:5]],
                source_X_unchanged=ref.transformed is original,external_state_sums=res.diagnostics['external_state_sums'],
                eigenpair_residual_cm=res.diagnostics['max_eigenpair_residual_cm'],wall_seconds=time.perf_counter()-tick)
            if previous is not None:
                info['frequency_change_cm']=e-previous['origin_cm']
                info['intensity_relative_change']=abs(intensity-previous['intensity_km_mol'])/(1e-5+max(abs(intensity),abs(previous['intensity_km_mol'])))
            history.append(info);frame=(np.array(res.states),res.vectors[:,[g,t]]);previous=info
            np.savez(output/f'mode{mode}_threshold{threshold}_solution.npz',states=np.array(res.states),energies_cm=res.energies_cm,
                vectors=res.vectors,tracked_roots=[g,t])
            print('CLOSURE_COMPLETED',kind,mode,json.dumps(info),flush=True)
        item=dict(field=kind,mode=mode,plan_sha256=plan['sha256'],initial_products=len(initial),history=history)
        case_path.write_text(json.dumps(item,indent=2)+'\n');checks.append(item)
        del ref,original
    (output/'summary.json').write_text(json.dumps(dict(plan=plan,checks=checks,complete=len(checks)==12),indent=2)+'\n')
    return checks


def retrack_formamide_contraction(kind):
    """Relabel saved eigensolutions without enlarging either selected or DVR bases.

    The existing 20-state solution supplies a character anchor. Follow it
    through the saved 32- and 48-state solutions with the shared PDVCI owner.
    Original checkpoints remain untouched; save the corrected labels separately.
    """
    from matrix_pdvci.vp2td_input import load_reference
    from matrix_pdvci.algebraic import PDVCI
    from matrix_pdvci.recycled_roots import embedded_root_overlaps,assign_roots_by_overlap_and_character
    import csv
    host=require_compute_host();tick=time.perf_counter()
    root=Path('docs/science/formamide_reduced_20261122/oracle')
    parent=root/f'complete_kinetic_{kind}'
    output=root/'tracking_overlap_character';output.mkdir(exist_ok=True)
    checks=[]
    for mode in range(1,13):
        frame=None;stages=[];cache_identity=None
        for keep in (20,32,48):
            directory=parent/f'K{keep}'/f'targets_{mode}_connected'
            record_path=directory/'mixed_refinement.json'
            record=json.loads(record_path.read_text())
            increment=record['provenance']['mixed_increment']
            identity=(increment['coupled_DVR_cache'],increment['source_field_sha256'])
            if cache_identity is not None and identity!=cache_identity:
                raise ValueError('Cannot compare incompatible one-mode basis functions or fields')
            cache_identity=identity
            archive,=tuple((parent/f'K{keep}').glob('complete_reference_*.npz'))
            reference,_=load_reference(archive,properties=(f'character{mode-1}',),use_native=False)
            with np.load(directory/'mixed_refinement_solution.npz') as stored:
                states=stored['states'];vectors=stored['vectors'];energies=stored['energies_cm']
                old_roots=stored['tracked_roots'];moments=stored['transition_matrices']
            # Reuse the same algebraic projection/counterterms as production;
            # no new reference, external sums, promotion, or extra product.
            solver=PDVCI(reference,tuple(map(tuple,states)),max_states=len(states))
            if solver.states!=tuple(map(tuple,states)):
                raise ValueError('Retracking must not alter the saved selected products')
            result=solver.solve(roots=len(states),matrix_free=False)
            energy_error=float(np.max(abs(result.energies_cm-energies)))
            if energy_error>1e-6:raise ValueError('Saved eigensolution does not match its frozen operator')
            # Contract the freshly projected character with the ORIGINAL
            # saved eigenvectors, preserving phases and any degenerate gauge.
            operator=sum(result.property_grades[f'character{mode-1}'][1:],result.property_grades[f'character{mode-1}'][0])
            character_matrix=vectors.conj().T@(operator@vectors)
            overlap=None if frame is None else embedded_root_overlaps(*frame,states,vectors)
            vacuum=np.flatnonzero(np.all(states==0,axis=1))
            if len(vacuum)!=1:raise ValueError('Unique vacuum product required')
            ground_character=abs(vectors[vacuum])**2
            ground_roots,ground_audit=assign_roots_by_overlap_and_character(ground_character,None if overlap is None else overlap[:1])
            ground=int(ground_roots[0]);excited=np.delete(np.arange(len(energies)),ground)
            character=abs(character_matrix[ground,excited][None,:])**2
            assigned,audit=assign_roots_by_overlap_and_character(character,None if overlap is None else overlap[1:,excited])
            target=int(excited[assigned[0]]);roots=np.array([ground,target])
            origin=float(energies[target]-energies[ground])
            intensity=float(16.194107547*origin*np.sum(abs(moments[:,ground,target])**2))
            stage=dict(retained_states=keep,products=len(states),origin_cm=origin,intensity_km_mol=intensity,
                roots=roots.tolist(),previous_roots=old_roots.tolist(),
                relabeled=not np.array_equal(roots,old_roots),state_tracking=audit,ground_tracking=ground_audit,
                original_selected_converged=record['selected_converged'],
                selected_sequence_revalidated=False,
                saved_eigenvalues_maximum_difference_cm=energy_error,
                external_state_sums=result.diagnostics['external_state_sums'],
                input_record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest())
            stages.append(stage);frame=(states,vectors[:,roots])
            np.savez(output/f'{kind}_mode{mode}_K{keep}_labels.npz',tracked_roots=roots,
                origins_cm=[0.,origin],intensities_km_mol=[0.,intensity])
            print('RETRACKED',kind,mode,json.dumps(stage),flush=True)
            del result,solver,reference,operator,character_matrix
        low,high=stages[-2:]
        de=abs(high['origin_cm']-low['origin_cm'])
        di=abs(high['intensity_km_mol']-low['intensity_km_mol'])/(1e-5+max(abs(high['intensity_km_mol']),abs(low['intensity_km_mol'])))
        continuous=all(not s['state_tracking']['unresolved_overlap_labels'] and
            not s['ground_tracking']['unresolved_overlap_labels'] and not s['state_tracking']['missing_character_labels'] for s in stages[1:])
        checks.append(dict(field=kind,mode=mode,stages=stages,origin_change_cm=de,intensity_relative_change=di,
            identity_continuous_from_anchor=continuous,contraction_stable=de<.2 and di<.01 and continuous,
            passed=de<.2 and di<.01 and continuous and all(s['original_selected_converged']for s in stages[-2:])))
        report=dict(host=host,field=kind,retained_states=[32,48],anchor_states=20,
            frequency_tolerance_cm=.2,intensity_relative_tolerance=.01,
            scope='Same frozen operators and original selected spaces; corrected labels, no basis enlargement',
            original_checkpoints_modified=False,selection_histories_revalidated=False,
            checks=checks,complete=len(checks)==12,passed=len(checks)==12 and all(c['passed']for c in checks),
            elapsed_seconds=time.perf_counter()-tick)
        (output/f'{kind}_K32_K48.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/f'{kind}_K32_K48.csv').open('w')as stream:
        columns=('field','mode','origin_K32_cm','origin_K48_cm','intensity_K32_km_mol','intensity_K48_km_mol',
            'origin_change_cm','intensity_relative_change','identity_continuous_from_anchor','passed')
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n');writer.writeheader()
        for c in checks:
            row={k:c[k]for k in columns if k in c}
            for keep,stage in zip((32,48),c['stages'][-2:]):
                row[f'origin_K{keep}_cm']=stage['origin_cm'];row[f'intensity_K{keep}_km_mol']=stage['intensity_km_mol']
            writer.writerow(row)
    return report


def main():
    host = require_compute_host()
    parser=argparse.ArgumentParser()
    parser.add_argument('--lam-keep', type=int, default=20)
    parser.add_argument('--max-selected', type=int, default=128)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--essential-eg',choices=('plan','acquire','fit','benchmark','audit','replay','operators'))
    parser.add_argument('--essential-field',type=Path)
    parser.add_argument('--target-mode',type=int)
    parser.add_argument('--essential-targets',action='store_true')
    parser.add_argument('--connected-domain',action='store_true')
    parser.add_argument('--potential-only',action='store_true')
    parser.add_argument('--kinetic-control',choices=('quadratic','essential'))
    parser.add_argument('--contraction-check',action='store_true')
    parser.add_argument('--fixed-ci-field',choices=('quadratic','essential'))
    parser.add_argument('--contraction-levels',type=int,nargs=2,default=(32,48))
    parser.add_argument('--fixed-ci-ambiguous-only',action='store_true')
    parser.add_argument('--resonance-closure-control',choices=('quadratic','essential'))
    parser.add_argument('--shared-fundamentals',choices=('quadratic','essential'))
    parser.add_argument('--shared-energy-ceiling',type=float,default=4500.)
    parser.add_argument('--shared-seed-ceiling',type=float,default=4500.)
    parser.add_argument('--shared-report',choices=('quadratic','essential'))
    parser.add_argument('--contraction-retrack',choices=('quadratic','essential'))
    parser.add_argument('--projection-baseline',type=Path)
    parser.add_argument('--neighbor-index-baseline',type=Path)
    parser.add_argument('--baseline-acquire', action='store_true')
    parser.add_argument('--baseline-fit', action='store_true')
    parser.add_argument('--baseline-contract', action='store_true')
    parser.add_argument('--baseline-reference-timing', action='store_true')
    parser.add_argument('--baseline-solve', action='store_true')
    parser.add_argument('--mixed-refinement', action='store_true')
    parser.add_argument('--sam-max-quanta',type=int,default=3)
    parser.add_argument('--coupled-lam-keep',type=int)
    parser.add_argument('--wagging-domain-acquire', action='store_true')
    parser.add_argument('--lam-source-acquire', action='store_true')
    args=parser.parse_args()
    if args.shared_report:report_shared_formamide_fundamentals(args.shared_report);return
    if args.shared_fundamentals:solve_shared_formamide_fundamentals(args.shared_fundamentals,args.shared_energy_ceiling,args.shared_seed_ceiling);return
    if args.resonance_closure_control:control_formamide_resonance_closure(args.resonance_closure_control);return
    if args.fixed_ci_field:check_formamide_contraction_stability(*args.contraction_levels,kind=args.fixed_ci_field,ambiguous_only=args.fixed_ci_ambiguous_only);return
    if args.contraction_retrack:retrack_formamide_contraction(args.contraction_retrack);return
    if args.neighbor_index_baseline is not None:benchmark_formamide_neighbor_index(args.neighbor_index_baseline);return
    if args.projection_baseline is not None:benchmark_formamide_projection(args.projection_baseline);return
    if args.contraction_check:check_formamide_contraction_stability();return
    if args.essential_targets:
        run_essential_formamide_targets(args.max_selected,connected_domain=args.connected_domain,potential_only=args.potential_only,kinetic_control=args.kinetic_control,coupled_lam_keep=args.coupled_lam_keep);return
    if args.essential_eg:
        if args.essential_eg=='benchmark':benchmark_formamide_essential_reuse();return
        if args.essential_eg=='audit':audit_formamide_essential_costs();return
        if args.essential_eg=='replay':replay_formamide_essential_keymaker();return
        if args.essential_eg=='operators':
            solve_harmonic_baseline(maximum_selected=128,mixed_refinement=True,essential_field_path=Path('docs/science/formamide_reduced_20261122/oracle/essential_eg_parity/selected_couplings.json'),operators_only=True);return
        formamide_essential_eg(args.essential_eg);return
    if args.baseline_acquire:
        acquire_harmonic_baseline()
        return
    if args.wagging_domain_acquire:
        acquire_harmonic_baseline(wagging_extension=True)
        return
    if args.lam_source_acquire:
        acquire_harmonic_baseline(lam_source_control=True)
        return
    if args.baseline_fit:
        fit_baseline_diagonals()
        return
    if args.baseline_reference_timing:
        contract_baseline_lam(production_only=True)
        return
    if args.baseline_contract:
        contract_baseline_lam()
        return
    if args.mixed_refinement:
        if args.essential_field is None:raise ValueError('Historical large-P campaigns are closed; use a qualified --essential-field')
        solve_harmonic_baseline(maximum_selected=args.max_selected,mixed_refinement=True,coupled_lam_keep=args.coupled_lam_keep,maximum_quanta=2,essential_field_path=args.essential_field,target_modes=None if args.target_mode is None else (args.target_mode-1,),connected_domain=args.connected_domain,potential_only=args.potential_only,kinetic_control=args.kinetic_control)
        return
    if args.baseline_solve:
        solve_harmonic_baseline(maximum_selected=args.max_selected,target_modes=None if args.target_mode is None else (args.target_mode-1,),connected_domain=args.connected_domain)
        return
    if args.audit_only:
        source=Path.home()/'pdvci-vscf-20261027/experiments/20261028_formamide_zaff'
        source_lam=Path.home()/'morpheus_fam/IR_FAM_20261024/DVR_three_H'
        out=Path('docs/science/formamide_reduced_20261122/oracle');out.mkdir(parents=True,exist_ok=True)
        costs=recorded_electronic_costs
        report=dict(host=host,standard_gvpt2={},three_lam_source=costs(source_lam.glob('points/*/output.log')),
            reduced_energy_gradient_acquisition_measured=False,
            elapsed_interpretation='Sum of individual job elapsed times; not parallel campaign wall time',
            reduced_total_cost_status='not measurable from archived Hessian-rich jobs; no electronic speedup inferred')
        for name in ('full_quartic','full_quartic_h005'):
            plan=json.loads((source/name/'plan.json').read_text())
            ids={r['point_id'] for r in plan['requests'] if r['name'].startswith('axis_')}
            report['standard_gvpt2'][name]=costs(source/name/'points'/i/'output.log' for i in ids)
        report['shared_response_acquisition']=costs(p for folder in ('full_quartic','full_quartic_h005') for p in (source/folder/'points').glob('*/output.log'))
        baseline=out/'harmonic_baseline'
        if (baseline/'acquired.json').exists():
            report['harmonic_anharmonic_baseline_acquisition']=costs(baseline.glob('*/output.log'))
            report['reduced_energy_gradient_acquisition_measured']=True
            report['reduced_total_cost_status']='Hamiltonian energy/gradient acquisition measured; common reference Hessian and response acquisition must also be included'
        origin=Path.home()/'morpheus_fam/IR_FAM_20261024/DVR_NH2'
        points=json.loads((origin/'request.json').read_text())['points']
        reference=next(p for p in points if np.max(abs(np.array(p['q'])))<1e-12)
        reference_record=json.loads((origin/'points'/reference['id']/'result.json').read_text())
        reference_log=Path(reference_record['source']).parent/'output.log'
        report['shared_harmonic_hessian']=costs([reference_log])
        (out/'acquisition_cost_audit.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:{n:v for n,v in c.items() if n!='rows'} for k,c in report['standard_gvpt2'].items()}),flush=True)
        return
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/formamide_se'))
    from full_mode_operator import LAM,SAM,SharedWeakMoments,occupations
    from matrix_pdvci.mixed_algebraic import matrix_coordinate_terms,mixed_vp2td_reference
    from matrix_pdvci.algebraic import PDVCI,GradedBosonOperator,protect_diagonal_stretches
    from matrix_pdvci.vp2td_input import save_reference,load_reference
    from matrix_pdvci.algebraic_selection import rank_promotions
    root=Path('docs/science/formamide_reduced_20261122/oracle');root.mkdir(parents=True,exist_ok=True)
    source=Path.home()/'pdvci-vscf-20261027/experiments/20261028_formamide_zaff'
    origin=Path.home()/'morpheus_fam/IR_FAM_20261024'
    keep=args.lam_keep
    prefix=root/f'protected_L{keep}'
    status=prefix.with_suffix('.status.json')
    def note(stage,**kw):
        row=dict(host=host,stage=stage,**kw);status.write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True)
    started=time.perf_counter()
    field=np.load(source/'full_quartic/full_quartic_field.npz')
    jets=np.load(source/'full_mode/metric_G2.npz')
    chart=np.load(origin/'DVR_NH2/chart.npz')
    cache=np.load(source/'full_mode/LAM_basis80.npz')
    surf=np.load(source/'wagging_high_level/expanded_surface.npz')
    axes=tuple(surf[f'q{i}'] for i in (1,2,3))
    shared=SharedWeakMoments(cache['vectors'],axes,source/'full_mode/primitive_weak_moments80.npz')
    proj=shared.slice(keep);identity=proj.project(None,None,(0,0,0))
    if np.max(abs(identity-np.eye(keep)))>1e-8:raise ValueError('LAM basis is not orthonormal')
    lam_energies=cache['energies_cm'][:keep];freq=chart['frequencies_cm'][list(SAM)]
    archive=prefix.with_suffix('.npz')
    if archive.exists():
        reference,provenance=load_reference(archive,use_native=False)
        # All nine SAM diagonals stay perturbative in this reduced model;
        # the five physical bond stretches can never acquire a quartic ladder.
        if reference.protected_stretch_modes != tuple(range(9)) or getattr(reference,'diagonal_protection_version',None)!='identity-split-bch.v1':
            from matrix_pdvci.runtime import coefficient_memory_policy
            with coefficient_memory_policy(8*1024**3):
                reference=protect_diagonal_stretches(reference,tuple(range(9)))
            provenance['protected_stretch_indices']=list(reference.protected_stretch_modes)
            save_reference(archive,reference,provenance=provenance)
        note('reused_complete_protected_reference',seconds=time.perf_counter()-started)
    else:
        terms={1:[],2:[]}
        for degree,key in [(3,'cubic_cm'),(4,'quartic_cm')]:
            tensor=field[key]
            for ids in combinations_with_replacement(range(12),degree):
                c=float(tensor[ids])
                if not c or all(i in LAM for i in ids):continue
                counts=Counter(ids);c/=np.prod([factorial(k) for k in counts.values()])
                powers=tuple(counts.get(i,0) for i in LAM)
                words=tuple((j,'_'.join('q'*counts[i])) for j,i in enumerate(SAM) if counts[i])
                terms[degree-2].append((c*proj.project(None,None,powers),words))
        # Residual metric is already in ACTIVE order: never add the pure-LAM
        # metric a second time. Each p...p projection is primitive-before-prune.
        def kinetic(i,j,coordinates,c,grade):
            if not c:return
            powers=tuple(coordinates.count(k) for k in range(3))
            left=i if i<3 else None;right=j if j<3 else None
            words=[]
            for k in range(3,12):
                word=('p' if i==k else '')+'q'*coordinates.count(k)+('p' if j==k else '')
                if word:words.append((k-3,'_'.join(word)))
            terms[grade].append((c*proj.project(left,right,powers),tuple(words)))
        for i,j in product(range(12),repeat=2):
            kinetic(i,j,(),.5*jets['g0'][i,j],1)
            for k in range(12):
                kinetic(i,j,(k,),.5*jets['g1'][i,j,k],1)
                for l in range(k,12):
                    kinetic(i,j,(k,l),jets['g2'][i,j,k,l]*(.25 if k==l else .5),2)
        note('normal_ordering',first_terms=len(terms[1]),second_terms=len(terms[2]))
        first,second=[matrix_coordinate_terms(9,keep,terms[g]) for g in (1,2)]
        mu=np.load(Path.home()/'pdvci_xh_20261117/formamide_dipole_tensors.npz')
        props={}
        for component in range(3):
            pt=[[],[],[]]
            # Exact fitted pure-LAM dipole replaces, rather than supplements,
            # its local Taylor series. Other coefficients use the same chart.
            vectors=cache['vectors'][:,:keep]
            finite=vectors.conj().T@(surf['dipole_au'][...,component].ravel()[:,None]*vectors)
            pt[0].append((finite,()))
            for degree,key in ((1,'first'),(2,'second'),(3,'third')):
                tensor=mu[key][component]
                for ids in combinations_with_replacement(range(12),degree):
                    if all(i in LAM for i in ids):continue
                    counts=Counter(ids);c=tensor[ids]/np.prod([factorial(k) for k in counts.values()])
                    if not c:continue
                    powers=tuple(counts.get(i,0) for i in LAM)
                    words=tuple((j,'_'.join('q'*counts[i])) for j,i in enumerate(SAM) if counts[i])
                    pt[degree-1].append((c*proj.project(None,None,powers),words))
            props[f'mu{component}']=GradedBosonOperator(*(matrix_coordinate_terms(9,keep,t) for t in pt))
        note('preparing_complete_reference',first_monomials=len(first.coefficients),second_monomials=len(second.coefficients))
        from matrix_pdvci.runtime import coefficient_memory_policy
        with coefficient_memory_policy(8*1024**3):
            reference=mixed_vp2td_reference(freq,lam_energies,first,second,properties=props,
                resonance_window_cm=1e-8,progress=lambda stage,**kw:note(stage,**kw))
            reference=protect_diagonal_stretches(reference,tuple(range(9)))
        provenance=dict(field_sha256=hashlib.sha256((source/'full_quartic/full_quartic_field.npz').read_bytes()).hexdigest(),
            LAM_indices=list(LAM),SAM_indices=list(SAM),source_level='revDSD-PBEP86-D3BJ/jun-cc-pVTZ',
            acquisition_scope='archived Hessian-rich source; no measured energy/gradient-only acquisition cost',
            field_scope='all acquired mixed terms; original curvilinear normal chart; not a new primitive-only reduced fit',
            protected_stretch_indices=list(reference.protected_stretch_modes),
            preparation_wall_seconds=time.perf_counter()-started)
        save_reference(archive,reference,provenance=provenance)
        note('complete_reference_saved',seconds=time.perf_counter()-started)
    # Track the original three odd-coordinate fundamentals by saved q moments.
    qops=cache['qops'][:,:keep,:keep]
    _,lam_roots=linear_sum_assignment(-abs(qops[:,0,1:])**2)
    lam_roots=lam_roots+1
    vacuum=(0,)*9
    targets=[(0,*vacuum)]+[(int(k),*vacuum) for k in lam_roots]
    targets += [(0,*(int(j==i) for j in range(9))) for i in range(9)]
    solver=PDVCI(reference,targets,max_states=args.max_selected)
    domain=tuple((l,*s) for l in range(keep) for s in occupations(9,2)
        if lam_energies[l]-lam_energies[0]+np.dot(freq,s)<4500)
    history=[];last=None;stable=0;0.
    # Mixed-reference checkpoint resume is dispatched to its canonical owner above.
    while True:
        result=solver.solve(roots=len(solver.states),matrix_free=False)
        target_rows=[solver.states.index(t) for t in targets]
        weights=abs(result.vectors[target_rows])**2
        _,roots=linear_sum_assignment(-weights)
        e=result.energies_cm[roots];gaps=e-e[0]
        moments=np.stack([result.transition_moments(f'mu{k}') for k in range(3)])
        strengths=np.sum(abs(moments[:,roots[0],roots])**2,axis=0)
        intensity=16.194107547*gaps*strengths
        de=di=None
        if last is not None:
            de=float(np.max(abs(gaps[1:]-last[0][1:])))
            di=float(np.max(abs(intensity[1:]-last[1][1:])/(.01+np.maximum(abs(intensity[1:]),abs(last[1][1:])))))
            stable=stable+1 if de<.2 and di<.01 else 0
        history.append(dict(products=len(solver.states),candidate_sam_max_quanta=provenance.get('candidate_sam_max_quanta',3),origins_cm=gaps.tolist(),intensities_km_mol=intensity.tolist(),
            target_weights=weights[np.arange(len(targets)),roots].tolist(),energy_change_cm=de,intensity_change=di))
        note('selected_control',**history[-1])
        report=dict(host=host,provenance=provenance,history=history,converged=stable>=2,
            diagnostics=dict(result.diagnostics),elapsed_seconds=time.perf_counter()-started,
            intensity_status='contraction and selection controls only; dipole/source/domain qualification also required')
        prefix.with_suffix('.json').write_text(json.dumps(report,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x))+'\n')
        np.savez(prefix.with_name(prefix.name+'_solution.npz'),states=np.array(solver.states),energies_cm=result.energies_cm,
            vectors=result.vectors,transition_matrices=moments,tracked_roots=roots)
        if stable>=2 or len(solver.states)>=args.max_selected:break
        partners,selection=rank_promotions(reference,solver.states,result.vectors[:,roots],e,domain,
            min(16,args.max_selected-len(solver.states)),property_weight=.01)
        if not partners:break
        last=(gaps,intensity);solver.promote(partners)
    note('finished',converged=stable>=2,selected=len(solver.states))


if __name__=='__main__':main()
