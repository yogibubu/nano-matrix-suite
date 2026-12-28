"""Methanol acquisition using the existing mixed-GF, chart and E/G owners.

This file orchestrates a molecular application; it defines no fitting,
dressing, selection or nuclear eigensolver. The public CH5O2 scalar surface
archived in another campaign is not the revDSD electronic reference here.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from full_metric_benchmark_common import require_compute_host

ROOT = Path('docs/science/methanol_reduced_20261123/oracle/xh_local')
SOURCE = Path.home() / 'MATRIX-runs/oh-ch3oh-20261030'
FCHK = SOURCE / 'electronic_reference/revDSD_jun_cc_pVTZ/methanol/minimum_optfreq.fchk'
DEFINITION = SOURCE / 'output/internal_coordinates/methanol.xyzin'
CM = 219474.6313705
BOHR = .529177210903


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda a: a.tolist())+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference():
    return prepare_molecular_reference(ROOT,FCHK,DEFINITION,periodic=True,
        source_level='revDSD-PBEP86-D3(BJ)/jun-cc-pVTZ',molecule='Methanol',local_bond_policy='terminal')


def prepare_molecular_reference(root,fchk,definition_path,*,periodic,source_level,molecule,local_bond_policy="terminal"):
    """Use one actual revDSD Hessian and retain its residual force contraction."""
    from matrix_gaussian.fchk import read_gaussian_fchk, lower_to_symmetric
    from matrix_gf.mixed_reference import build_mixed_gf_reference
    from matrix_smith import (read_gic_definition_from_xyzin,
        build_eckart_constrained_gic_chart, build_gic_b_matrix, build_primitive_b_matrix)
    host = require_compute_host()
    raw = read_gaussian_fchk(fchk)
    xyz = raw.cartesian_coordinates_bohr.reshape(-1, 3)*BOHR
    masses = raw.masses_amu
    definition = read_gic_definition_from_xyzin(definition_path)
    chart = build_eckart_constrained_gic_chart(definition, xyz, masses,
        tolerance=1.e-12, max_iterations=80)
    n = definition.rank
    assert n == xyz.size-6
    zero = np.zeros(n)
    identity = np.eye(n)

    def tangent(q):
        x = chart.geometry_at_displacement_angstrom(q)
        b = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=x).rows)
        return np.linalg.solve(np.vstack((b, chart.rigid_constraint_rows)),
            np.vstack((identity, np.zeros((6, n)))))

    j = tangent(zero)
    # This differentiates the analytic constrained Jacobian, not SVD vectors.
    # The actual nonzero source force is retained in the Hessian pullback.
    h = 1.e-4
    second = np.stack([(tangent(h*e)-tangent(-h*e))/(2*h) for e in identity], axis=-1)
    second = .5*(second+second.swapaxes(1, 2))
    force = raw.cartesian_gradient_hartree_per_bohr.reshape(-1)/BOHR
    hcart = lower_to_symmetric(raw.cartesian_hessian_lower)/BOHR**2
    f = j.T@hcart@j+np.einsum('a,aij->ij', force, second)
    g = np.linalg.inv(j.T@(np.repeat(masses, 3)[:, None]*j))*BOHR**2
    primitives = list(definition.primitives)
    pb = np.asarray(build_primitive_b_matrix(definition, coordinates_angstrom=xyz).rows)
    from matrix_gf.mixed_reference import select_chemical_local_coordinates
    selection = select_chemical_local_coordinates(definition, primitive_rows=pb@j)
    if local_bond_policy == 'terminal':
        bonds = [i for i, family in zip(selection['indices'], selection['families']) if family == 'terminal_stretch']
        torsions = [i for i, family in zip(selection['indices'], selection['families']) if family == 'torsion']
        inversions = [i for i, family in zip(selection['indices'], selection['families']) if family == 'inversion']
        if inversions or len(torsions) != int(periodic):
            raise ValueError('Declare a DVR plan for every selected torsion/inversion before acquisition')
    else:
        if local_bond_policy not in ('all', 'XH'):raise ValueError('Unknown local-coordinate policy')
        bonds = [i for i, p in enumerate(primitives) if p.function == 'R' and
                 (local_bond_policy == 'all' or any(int(raw.atomic_numbers[a-1]) == 1 for a in p.atoms))]
        torsions = [i for i, p in enumerate(primitives) if p.function == 'D']
    if not bonds or periodic and not torsions:raise ValueError('Physical local bond/torsion rows required')
    local = pb[bonds+([torsions[0]] if periodic else [])]@j
    mixed = build_mixed_gf_reference(f, g, local)
    factors = np.sqrt(mixed.frequencies_cm/(CM*np.diag(mixed.force_constants)))
    if periodic:factors[len(bonds)] = 1.  # Physical periodic angle, not a normal mode.
    mapping = mixed.displacement*factors[None, :]
    gmix = np.linalg.inv(mapping)@g@np.linalg.inv(mapping).T
    fmix = mapping.T@f@mapping
    m=len(local)
    assert np.allclose(local@mapping, np.diag(factors[:m])@np.eye(n)[:m], atol=1.e-9)
    # Independent finite-coordinate check of the analytic first derivative.
    error = max(np.max(abs((chart.geometry_at_displacement_angstrom(h*e)
        -chart.geometry_at_displacement_angstrom(-h*e)).ravel()/(2*h)-j[:, k]))
        for k, e in enumerate(identity))
    if error > 1.e-6:
        raise ValueError('Constrained coordinate derivative fails independent value check')
    if max(abs(force)) > 2.e-6:
        raise ValueError('Source is not qualified as a stationary perturbative reference')
    root.mkdir(parents=True, exist_ok=True)
    provenance = dict(host=host, reference_fchk=str(fchk), reference_sha256=sha(fchk),
        definition_sha256=sha(definition_path), source_level=source_level,
        source_gradient_max_hartree_per_A=float(max(abs(force))),
        residual_force_curvature_max_hartree=float(abs(np.einsum('a,aij->ij',force,second)).max()),
        coordinate_first_derivative_error_A=float(error),
        local_bond_policy=local_bond_policy,local_bonds=[list(primitives[k].atoms) for k in bonds],
        local_torsion=list(primitives[torsions[0]].atoms) if periodic else None,
        normal_complement=n-m, source_hessian_reused=True,
        old_public_scalar_field_reused=False, experimental_data_used=False)
    if local_bond_policy=='all':provenance.pop('local_bond_policy')
    frozen = root/'reference_identity.json'
    if frozen.exists() and json.loads(frozen.read_text()) != provenance:
        previous = json.loads(frozen.read_text())
        old_physical = {k:v for k,v in previous.items() if k != 'local_bond_policy'}
        new_physical = {k:v for k,v in provenance.items() if k != 'local_bond_policy'}
        if local_bond_policy != 'terminal' or old_physical != new_physical:
            raise ValueError('Reference changed: preserve existing acquisition')
        provenance = previous  # Preserve identities of identical completed observations.
    if local_bond_policy == 'terminal':
        save(root/'coordinate_selection_audit.json', dict(selection,
            frozen_reference_sha256=sha(frozen) if frozen.exists() else None,
            physical_coordinates_unchanged=frozen.exists()))
    save(frozen, provenance)
    arrays=dict(mapping=mapping, f2=fmix, g0=gmix,
        reference_A=xyz, masses_amu=masses, gradient_hartree_per_q=force@j@mapping,
        energy_hartree=raw.total_energy_hartree, frequencies_cm=mixed.frequencies_cm,
        source_first_A=j, source_second_A=second)
    if (root/'mixed_gf.npz').exists():
        saved=np.load(root/'mixed_gf.npz')
        if any(not np.allclose(saved[k],value,rtol=1e-12,atol=1e-14) for k,value in arrays.items()):
            raise ValueError('Frozen mixed reference arrays changed')
    else:np.savez(root/'mixed_gf.npz',**arrays)
    from matrix_chem.topology.elements import atomic_symbol
    cfg = dict(reference_A=xyz, masses_amu=masses, sonic_displacement_per_q=identity,
        symbols=tuple(atomic_symbol(int(z)) for z in raw.atomic_numbers),
        molecule_name=molecule+' reduced curvilinear field')
    return raw, definition, chart, cfg, mapping, provenance


def acquire():
    """Frozen, resumable diagonal-gradient and global torsion acquisition."""
    from matrix_chem.geometry_alignment import rotation_matrix_from_vector
    from matrix_smith.curvilinear_tunneling import mass_eckart_align
    from matrix_smith import evaluate_gic_values
    from complete_formamide_comparison import run_formamide_gradient_points
    raw, definition, chart, cfg, mapping, provenance = reference()
    points = [];nbonds=len(provenance["local_bonds"]);lam_index=nbonds
    # Same four-gradient diagonal stencil as the existing formamide owner.
    for i in list(range(nbonds))+list(range(nbonds+1,12)):
        step = .1
        if i < nbonds:
            # Local row scale is the physical bond increment per dimensionless q.
            from matrix_smith import build_primitive_b_matrix
            pb = np.asarray(build_primitive_b_matrix(definition, coordinates_angstrom=cfg['reference_A']).rows)
            bi = [k for k,p in enumerate(definition.primitives) if p.function == 'R' and list(p.atoms) in provenance['local_bonds']][i]
            step = .01/abs((pb[bi]@np.linalg.solve(
                np.vstack((chart.frozen_b_per_angstrom, chart.rigid_constraint_rows)),
                np.vstack((mapping, np.zeros((6, 12))))))[i])
        for multiple in (-2, -1, 1, 2):
            q = np.zeros(12); q[i] = multiple*step
            points.append(dict(id=f'diag{i:02d}_{multiple:+d}', mixed_q=q.tolist(),
                geometry_A=chart.geometry_at_displacement_angstrom(mapping@q).tolist(),
                role='diagonal_gradient'))
    # Whole-circle points are fixed before fitting. Dense DVR nodes are never QM jobs.
    # The independent 15+60k-degree points do not enter the Fourier fit.
    xyz = cfg['reference_A']
    axis = xyz[1]-xyz[0]; axis /= np.linalg.norm(axis)
    atoms = provenance['local_torsion']; moving = atoms[-1]-1
    trial = xyz.copy()
    trial[moving] = xyz[1]+(xyz[moving]-xyz[1])@rotation_matrix_from_vector(.001*axis)
    v0 = evaluate_gic_values(definition, coordinates_angstrom=xyz)
    v1 = evaluate_gic_values(definition, coordinates_angstrom=trial)
    inverse = np.linalg.inv(mapping)
    sign = np.sign((inverse@(v1-v0))[lam_index])
    for degree in list(range(30, 360, 30))+list(range(15, 360, 60)):
        angle = np.deg2rad(degree)
        x = xyz.copy()
        x[moving] = xyz[1]+(xyz[moving]-xyz[1])@rotation_matrix_from_vector(sign*angle*axis)
        x = mass_eckart_align(x, xyz, cfg['masses_amu'])
        actual = evaluate_gic_values(definition, coordinates_angstrom=x)-v0
        actual = inverse@actual
        assert max(abs(np.delete(actual, lam_index))) < 1.e-7
        q = np.zeros(12); q[lam_index] = angle
        points.append(dict(id=f'torsion_{degree:03d}', mixed_q=q.tolist(),
            geometry_A=x.tolist(), role='torsion_validation' if degree%30 else 'torsion_training'))
    plan = dict(schema='matrix.methanol.essential_eg_acquisition.v1',
        reference=provenance, points=points, new_gradient_jobs=len(points),
        maximum_concurrent_jobs=4, threads_per_job=8, memory_GB_per_job=64,
        displaced_Hessians=0, diagonal_stretches='one-dimensional VPT2 only',
        torsion='periodic analytic Fourier fit before DVR; no electronic extrapolation',
        Fourier_degree=6, validation_max_energy_error_cm=2.,
        validation_max_step_scaled_torque_error_cm=2.,
        resource_budget_is_convergence_criterion=False)
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    plan['sha256'] = digest
    path = ROOT/'acquisition_plan.json'
    if path.exists() and json.loads(path.read_text())['sha256'] != digest:
        raise ValueError('Frozen acquisition plan changed')
    save(path, plan)
    print('FROZEN_PLAN', len(points), digest, flush=True)
    origin = Path.home()/'morpheus_fam/IR_FAM_20261024'
    # Exact physical points are reusable after this linear coordinate change.
    oldroot=ROOT.parent;reused=0
    if (oldroot/'acquired.json').exists():
        old=json.loads((oldroot/'acquired.json').read_text())['results']
        transport=np.linalg.solve(np.load(oldroot/'mixed_gf.npz')['mapping'],mapping)
        for point in points:
            directory=ROOT/point['id'];destination=directory/'result.json'
            if destination.exists():continue
            matches=[r for r in old if np.max(abs(np.array(r['geometry_A'])-point['geometry_A']))<1e-9]
            if not matches:continue
            source=matches[0];directory.mkdir(exist_ok=True)
            value=dict(source,**point,plan_sha256=digest,
                gradient_hartree_per_mixed_q=(np.array(source['gradient_hartree_per_mixed_q'])@transport).tolist(),
                reused_source=str(oldroot/source['id']),new_electronic_job=False)
            save(destination,value)
            for name in ('output.log','state.fchk'):
                target=directory/name
                if not target.exists():target.symlink_to((oldroot/source['id']/name).resolve())
            reused+=1
    print('METHANOL_EXACT_OBSERVATIONS_REUSED',reused,flush=True)
    started = time.perf_counter()
    result = run_formamide_gradient_points(ROOT, points, cfg, chart, definition,
        mapping, origin, digest)
    save(ROOT/'acquired.json',dict(plan_sha256=digest, results=result,
        invocation_wall_seconds=time.perf_counter()-started))
    print('ACQUISITION_COMPLETE', len(result), flush=True)


def status():
    require_compute_host()
    p = ROOT/'acquisition_plan.json'
    if not p.exists():
        print('No frozen acquisition launched'); return
    plan = json.loads(p.read_text())
    done = [r['id'] for r in plan['points'] if (ROOT/r['id']/'result.json').exists()]
    print(json.dumps(dict(completed=len(done), planned=len(plan['points']), completed_ids=done)))


def fit():
    """Reuse the registered anchored Fourier E/G fit and diagonal stencils."""
    from matrix_dvr.anchored_periodic_eg import run_anchored_periodic_eg_request
    from matrix_architect.acquisition import _finite_difference_derivative_weights
    from complete_formamide_comparison import recorded_electronic_costs
    require_compute_host()
    started = time.perf_counter()
    plan = json.loads((ROOT/'acquisition_plan.json').read_text())
    records = json.loads((ROOT/'acquired.json').read_text())
    assert records['plan_sha256'] == plan['sha256']
    data = np.load(ROOT/'mixed_gf.npz');lam_index=len(plan['reference']['local_bonds'])
    torsion = [r for r in records['results'] if r['id'].startswith('torsion_')]
    angles = [0.]+[r['mixed_q'][lam_index] for r in torsion]
    energies = [0.]+[(r['energy_hartree']-float(data['energy_hartree']))*CM for r in torsion]
    torques = [float(data['gradient_hartree_per_q'][lam_index])*CM]+[
        r['gradient_hartree_per_mixed_q'][lam_index]*CM for r in torsion]
    validation = [i+1 for i,r in enumerate(torsion) if r['role']=='torsion_validation']
    request = dict(schema='matrix.dvr.analytic_surface_request.v1',family='anchored_periodic_eg',
        angles_radian=angles,energies_cm=energies,torques_cm_per_rad=torques,
        sample_budget=len(angles),adaptive_qm=False,validation_indices=validation,
        max_validation_error_cm=plan['validation_max_energy_error_cm'],
        reference_energy_cm=0., reference_torque_cm_per_rad=torques[0],
        reference_curvature_cm_per_rad2=float(data['f2'][lam_index,lam_index])*CM,
        fourier_degree=plan['Fourier_degree'], reflection_even=False,
        output_directory='torsion_fit')
    save(ROOT/'torsion_fit_request.json',request)
    path=run_anchored_periodic_eg_request(ROOT/'torsion_fit_request.json')
    result=json.loads(path.read_text())
    from matrix_dvr.anchored_periodic_eg import AnchoredPeriodicEG
    model=AnchoredPeriodicEG.from_dict(json.loads(Path(result['artifact']).read_text()))
    scaled_error=.3*max(abs(model.evaluate(np.asarray(angles)[validation],derivative=1)
        -np.asarray(torques)[validation]))
    result['heldout_step_scaled_torque_error_cm']=float(scaled_error)
    result['torque_gate_passed']=bool(scaled_error<=plan['validation_max_step_scaled_torque_error_cm'])
    save(path,result)
    if not result['torque_gate_passed']:
        raise ValueError('Frozen Fourier torque control failed; no new electronic points authorized')
    diagonals=[]
    for i in list(range(lam_index))+list(range(lam_index+1,12)):
        rows=[r for r in records['results'] if r['id'].startswith(f'diag{i:02d}_')]
        q=np.array([r['mixed_q'][i] for r in rows])
        grad=np.array([r['gradient_hartree_per_mixed_q'][i] for r in rows])
        weights=_finite_difference_derivative_weights(q,maximum_derivative=3)
        derivatives=weights@grad
        diagonals.append(dict(index=i,f3_hartree=float(derivatives[2]),
            f4_hartree=float(derivatives[3]),gradient_curvature_hartree=float(derivatives[1]),
            harmonic_curvature_hartree=float(data['f2'][i,i]),
            source_points=[r['id'] for r in rows],diagonal_stretches='VPT2 only' if i<lam_index else 'normal SAM'))
    save(ROOT/'SAM_diagonal_derivatives.json',diagonals)
    cost=recorded_electronic_costs([ROOT/r['id']/'output.log' for r in records['results']])
    save(ROOT/'initial_acquisition_cost.json',dict(electronic=cost,
        source_reference_Hessian='reused; original source cost must also be counted in a cold comparison',
        diagonal_and_Fourier_fit_seconds=time.perf_counter()-started,
        zero_new_electronic_DVR_grid_points=True))
    print('FOURIER_VALIDATED',result['validation_max_error_cm'],float(scaled_error),flush=True)


def contract():
    """Prune a periodic diagonal control through the existing LAM owner.

    This constant diagonal-metric control is the reference, not the coupled
    molecular spectrum. All mixed kinetic terms remain required downstream.
    """
    from matrix_dvr.anchored_periodic_eg import AnchoredPeriodicEG
    from matrix_rovib.lam_rotation import (LAMRotationSurface,prepare_lam_rotation_workspace,
        primitive_momentum_operators)
    from matrix_pdvci.basis import ContractedModeBasis,_word_operators
    from matrix_pdvci import save_mode_archive
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    require_compute_host()
    fit_result=json.loads((ROOT/'torsion_fit/analytic_surface_result.json').read_text())
    if fit_result['status']!='fit_validated' or not fit_result['torque_gate_passed']:
        raise ValueError('Qualified potential and independent torque controls required')
    model=AnchoredPeriodicEG.from_dict(json.loads(Path(fit_result['artifact']).read_text()))
    data=np.load(ROOT/'mixed_gf.npz');lam_index=len(json.loads((ROOT/'reference_identity.json').read_text())['local_bonds'])
    kinetic_cm=float(data['g0'][lam_index,lam_index])*HESSIAN_EIGENVALUE_TO_CM**2/CM
    MHz_per_cm=29979.2458
    previous=None;history=[]
    for size in (63,95,127):
        angles=np.arange(size)*2*np.pi/size
        potential=model.evaluate(angles)
        surface=LAMRotationSurface(coordinates=(angles,),potential_MHz=potential*MHz_per_cm,
            F_MHz=np.full((size,1,1),.5*kinetic_cm*MHz_per_cm),rho=np.zeros((size,3,1)),
            R_MHz=np.broadcast_to(np.eye(3),(size,3,3)).copy(),periodic=(True,),
            labels=('primitive CO torsion',),metadata=dict(source='qualified Fourier E/G field',
                kinetic_scope='constant diagonal reference only; mixed and variable metric controls required'))
        tick=time.perf_counter()
        workspace=prepare_lam_rotation_workspace(surface,lam_state_count=24,primitive_basis='fourier')
        basis=workspace.basis
        levels=basis.energies_MHz/MHz_per_cm
        keep=len(levels)  # Retain the complete degeneracy at the low-state cutoff.
        u=basis.vectors
        p=primitive_momentum_operators(surface)[0]
        coordinate=np.diag(np.sin(angles))
        operators={'identity':np.eye(keep),'h1d_cm':np.diag(levels),
            'q':u.conj().T@coordinate@u,
            'cos_tau':u.conj().T@(np.cos(angles)[:,None]*u)}
        for degree in range(1,5):
            operators[f'q{degree}']=u.conj().T@(np.sin(angles)[:,None]**degree*u)
        for name,matrix in _word_operators(coordinate,p).items():
            operators[name]=u.conj().T@matrix@u
        mode=ContractedModeBasis(label='methanol primitive periodic torsion',basis_kind='periodic DVR',
            energies_cm=levels,active_size=keep,virtual_size=keep,primitive_dimension=size,
            operators=operators,metadata=dict(coordinate='tau in radians',
                interaction_q='sin(tau); periodic linear-jet feature, not an unwrapped angle',
                primitive_nodes=angles.tolist(),primitive_vectors_real=u.real.tolist(),
                primitive_vectors_imag=u.imag.tolist(),kinetic_scope='constant diagonal reference',
                fit_sha256=sha(Path(fit_result['artifact']))))
        save_mode_archive(ROOT/f'torsion_reference_N{size}.npz',mode)
        change=None if previous is None or len(previous)!=keep else float(max(abs(levels-previous)))
        history.append(dict(primitive_size=size,retained_states=keep,levels_cm=levels.tolist(),
            max_24_absolute_level_change_cm=change,contraction_seconds=time.perf_counter()-tick))
        np.savez(ROOT/f'torsion_vectors_N{size}.npz',angles=angles,vectors=u,levels_cm=levels)
        print('TORSION_REFERENCE',size,change,levels[:7].tolist(),flush=True)
        if change is not None and change<1.e-4:break
        previous=levels
    converged=history[-1]['max_24_absolute_level_change_cm'] is not None and history[-1]['max_24_absolute_level_change_cm']<1.e-4
    save(ROOT/'torsion_reference_contraction.json',dict(history=history,
        diagonal_reference_basis_converged=converged,molecular_accepted=False,
        retained_states=history[-1]['retained_states'],grid_from_analytic_function_only=True,extra_QM_evaluations=0,
        remaining_controls=['variable and mixed kinetic terms','coupled target selection','transition operator qualification']))


def gvpt2():
    """Same electronic reference, established Gaussian complete GVPT2 control."""
    import os,shutil,subprocess
    from complete_formamide_comparison import recorded_electronic_costs
    host=require_compute_host()
    root=(ROOT/'gvpt2_standard').resolve();root.mkdir(parents=True,exist_ok=True)
    old=FCHK.with_suffix('.chk')
    content=(f'%oldchk={old}\n%chk=state.chk\n%mem=64GB\n%nprocshared=8\n'
        '#p revDSDPBEP86D3/jun-cc-pVTZ NoSymm Density=Current SCF=(Conver=10) '
        'Integral=SuperFineGrid Geom=AllCheck Guess=Read Freq=Anharmonic\n\n')
    inp=root/'input.gjf';log=root/'output.log'
    if inp.exists() and inp.read_text()!=content:raise ValueError('Frozen reference input changed')
    inp.write_text(content)
    save(root/'request.json',dict(host=host,source_fchk_sha256=sha(FCHK),
        input_sha256=sha(inp),level='revDSD-PBEP86-D3(BJ)/jun-cc-pVTZ',
        source_Hessian_reused=False,source_geometry_and_orbitals_reused=True,threads=8,memory_GB=64,
        role='established full normal-coordinate GVPT2 reference and common response source',
        stretching_diagonals='perturbative, not variational'))
    if not log.exists():
        scratch=root/'scratch';scratch.mkdir(exist_ok=True)
        with inp.open() as stream,log.open('w') as output:
            subprocess.run([shutil.which('gdv')],stdin=stream,stdout=output,
                stderr=subprocess.STDOUT,cwd=root,
                env=dict(os.environ,GAUSS_SCRDIR=str(scratch)),check=True)
    if 'Normal termination' not in log.read_text(errors='replace'):
        raise ValueError('Incomplete GVPT2 retained; inspect checkpoint before resuming')
    if not (root/'state.fchk').exists():
        subprocess.run([shutil.which('formchk'),'state.chk','state.fchk'],cwd=root,check=True)
    save(root/'electronic_cost.json',recorded_electronic_costs([log]))
    print('FULL_GVPT2_COMPLETE',flush=True)


def prepare_geometric_kinetic(chart,mapping,masses,*,step=.005):
    """Reuse analytic chart jets and the full metric; no electronic evaluations."""
    from functools import lru_cache
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric
    from matrix_dvr.differentiable_metric import flat_measure_scalar_cm
    n=mapping.shape[1];zero=np.zeros(n);eye=np.eye(n)
    @lru_cache(maxsize=2*n+2)
    def metric(point):
        x,j,k=chart.cartesian_jet(np.asarray(point),mapping)
        return cartesian_internal_rotation_metric(x,masses,j.reshape(x.shape+(n,)),k.reshape(x.shape+(n,n)))
    f0=metric(tuple(zero));g0=f0['kinetic_cm'][:n,:n];g1=f0['kinetic_first_cm'][:n,:n]
    g2=np.empty((n,)*4);ell2=np.empty((n,n))
    for i,e in enumerate(eye):
        plus,minus=metric(tuple(step*e)),metric(tuple(-step*e))
        g2[:,:,:,i]=(plus['kinetic_first_cm'][:n,:n]-minus['kinetic_first_cm'][:n,:n])/(2*step)
        ell2[:,i]=(plus['log_volume_gradient']-minus['log_volume_gradient'])/(2*step)
    g2=.5*(g2+g2.swapaxes(2,3));ell2=.5*(ell2+ell2.T)
    scalar=flat_measure_scalar_cm(g0,g1,f0['log_volume_gradient'],ell2)
    return dict(g0=g0,g1=g1,g2=g2,scalar_cm=scalar)


def prepare_common_operators(root,definition_path,response_fchk):
    """Compose existing analytic geometry, full metric and property owners."""
    from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
    from matrix_dvr.eckart_jet import audit_coordinate_jet
    from matrix_gaussian.anharmonic_dipole import read_gaussian_anharmonic_dipole
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_smith.curvilinear_tunneling import mass_eckart_align
    from matrix_trinity.gvpt2_spectroscopy import acquire_modal_property_derivatives_from_gradients
    require_compute_host();tick=time.perf_counter();root=Path(root)
    output=root/'common_operators.npz'
    identity=dict(mixed_reference_sha256=sha(root/'mixed_gf.npz'),response_fchk_sha256=sha(response_fchk),
        definition_sha256=sha(definition_path),metric_step=.005,property_step=.02,
        response_closure='Explicit printed-model closure: unavailable fully-distinct source D3 set to zero, not observations')
    if output.exists():
        if json.loads((root/'common_operator_identity.json').read_text())!=identity:raise ValueError('Frozen operator source changed')
        return output
    data=np.load(root/'mixed_gf.npz');mapping=data['mapping'];n=len(mapping)
    definition=read_gic_definition_from_xyzin(definition_path)
    chart=build_eckart_constrained_gic_chart(definition,data['reference_A'],data['masses_amu'],tolerance=1e-12,max_iterations=80)
    zero=np.zeros(n)
    kinetic=prepare_geometric_kinetic(chart,mapping,data['masses_amu'],step=identity['metric_step'])
    g0,g1,g2,scalar=(kinetic[k]for k in ('g0','g1','g2','scalar_cm'))
    x,j,k=chart.cartesian_jet(zero,mapping)
    # The independently solved coordinates have a 1e-12 residual tolerance;
    # a 3e-4 geometric stencil keeps its second-difference noise below the
    # unchanged 1e-4 jet acceptance gate. No electronic points are involved.
    audit=audit_coordinate_jet(lambda q:chart.geometry_at_displacement_angstrom(mapping@q).ravel(),j,k,step=3e-4)
    if not audit['passed']:raise ValueError('Independent Cartesian coordinate-jet check failed')
    source=read_gaussian_fchk(response_fchk)
    electrical=read_gaussian_anharmonic_dipole(response_fchk)
    original=source.cartesian_coordinates_bohr.reshape(-1,3)*BOHR
    aligned,rotation=mass_eckart_align(original,data['reference_A'],data['masses_amu'],return_rotation=True)
    if max(abs(aligned-data['reference_A']).ravel())>2.e-6:raise ValueError('Response is at another molecular geometry')
    target_center=np.average(data['reference_A'],axis=0,weights=data['masses_amu'])
    source_center=np.average(original,axis=0,weights=data['masses_amu'])
    mass=np.repeat(data['masses_amu'],3);v=electrical['displacements_qmw']
    d1,d2,d3=electrical['first_qmw'],electrical['second_qmw'],np.nan_to_num(electrical['third_qmw'],nan=0.)
    def gradient_at_q(q):
        x=chart.geometry_at_displacement_angstrom(q)
        b=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=x).rows)
        jac=np.linalg.solve(np.vstack((b,chart.rigid_constraint_rows)),np.vstack((np.eye(n),np.zeros((6,n)))))
        xs=(x-target_center)@rotation.T+source_center
        qm=v@(mass*((xs-original)/BOHR).ravel())
        local=d1+np.einsum('aij,j->ai',d2,qm,optimize=True)+.5*np.einsum('aijk,j,k->ai',d3,qm,qm,optimize=True)
        cart=(local@v)*mass[None,:]/BOHR
        cart=np.einsum('ac,aib,bj->cij',rotation,cart.reshape(3,-1,3),rotation).reshape(3,-1)
        return cart@jac
    print('PROPERTY_TRANSPORT_BEGIN',n,flush=True)
    prop=acquire_modal_property_derivatives_from_gradients(gradient_at_q,mapping,component_count=3,
        step_dimensionless=identity['property_step'],single_mode_only=False)
    np.savez_compressed(output,g0=g0,g1=g1,g2=g2,scalar_cm=scalar,
        mu1=prop.first,mu2=prop.second,mu3=prop.third,
        source_D3_acquired_mask=electrical['third_acquired_mask'])
    save(root/'common_operator_identity.json',identity)
    save(root/'common_operator_checks.json',dict(host=require_compute_host(),coordinate_jet=audit,
        electrical_source=electrical['provenance'],response_geometry_max_error_A=float(abs(aligned-data['reference_A']).max()),
        numerical_preparation_seconds=time.perf_counter()-tick,new_electronic_points=0,
        metric='complete internal/rotation metric; original fixed Eckart coordinate chart',
        response_scope=identity['response_closure']))
    print('COMMON_OPERATORS_COMPLETE',n,time.perf_counter()-tick,flush=True)
    return output


def prepare_coupled_model(root,*,lam_indices=(),mode_paths=(),resonance_window_cm=200.,output_name="harmonically_coupled",complete_kinetic=False,diagonal_window=None,mixing_threshold=None):
    """Assemble all quadratic couplings with the existing algebraic owners."""
    from itertools import combinations_with_replacement
    from collections import Counter
    from math import factorial
    from matrix_gf.mixed_reference import build_mixed_gf_reference
    from matrix_pdvci import load_mode_archive
    from matrix_pdvci.algebraic import (algebraic_vp2td_reference,coordinate_terms,
        GradedBosonOperator,protect_diagonal_stretches)
    from matrix_pdvci.product_algebraic import product_reference_with_accurate_modes
    from matrix_pdvci.vp2td_input import save_reference
    from matrix_pdvci.runtime import coefficient_memory_policy
    require_compute_host();root=Path(root);tick=time.perf_counter()
    data=np.load(root/'mixed_gf.npz');ops=np.load(root/'common_operators.npz')
    n=len(data['mapping']);lam=tuple(lam_indices);sam=tuple(i for i in range(n) if i not in lam)
    local=json.loads((root/'reference_identity.json').read_text())['local_bonds'];len(local)
    f2=data['f2']*CM;g0,g1,g2=(ops[k] for k in ('g0','g1','g2'))
    frequencies=np.sqrt(np.diag(f2)*np.diag(g0))
    modes=tuple(load_mode_archive(Path(p)) for p in mode_paths)
    if len(modes)!=len(lam):raise ValueError('One saved DVR factor per LAM required')
    def factors(items):
        a=[];b=[]
        for i,word in items:
            (a if i in lam else b).append(((lam if i in lam else sam).index(i),word))
        return tuple(a),tuple(b)
    first=[];second=[] if modes and modes[0].metadata.get('full_scalar_in_local_reference') else [(float(ops['scalar_cm']),(),())];harmonic=[]
    for i in sam:
        a,b=factors(((i,'q'),))
        first.append((float(data['gradient_hartree_per_q'][i])*CM,a,b))
    for row in json.loads((root/'SAM_diagonal_derivatives.json').read_text()):
        i=row['index'];a,b=factors(((i,'q_q_q'),));first.append((CM*row['f3_hartree']/6,a,b))
        a,b=factors(((i,'q_q_q_q'),));second.append((CM*row['f4_hartree']/24,a,b))
        a,b=factors(((i,'p_q_p'),));first.append((.5*float(g1[i,i,i]),a,b))
        a,b=factors(((i,'p_q_q_p'),));second.append((.25*float(g2[i,i,i,i]),a,b))
    for i in range(n):
        for j in range(i):
            for matrix,word,kind in ((f2,'q','potential'),(g0,'p','kinetic')):
                value=float(matrix[i,j]);a,b=factors(((i,word),(j,word)))
                first.append((value,a,b));harmonic.append(dict(i=i,j=j,kind=kind,coefficient_cm=value))
    if complete_kinetic:
        from itertools import product
        for degree,tensor in ((1,g1),(2,g2)):
            for ids in product(range(n),repeat=degree+2):
                i,j,*extra=ids
                if len(set(ids))==1:continue # SAM diagonal already included; LAM diagonal is DVR.
                value=(.5 if degree==1 else .25)*float(tensor[ids])
                if abs(value)<1e-10:continue # existing geometric coefficient precision
                a,b=factors([(i,'p')]+[(k,'q')for k in extra]+[(j,'p')])
                (first if degree==1 else second).append((value,a,b))
    # Full-normal characters identify comparable fundamentals independently
    # of the local product-state order. They use the same harmonic F and G.
    normal=build_mixed_gf_reference(data['f2'],data['g0'],np.zeros((0,n)))
    transform=normal.displacement*np.sqrt(normal.frequencies_cm/(CM*np.diag(normal.force_constants)))[None,:]
    character=np.linalg.inv(transform)
    properties={}
    for c in range(3):
        grades=[[],[],[]]
        for degree in (1,2,3):
            tensor=ops[f'mu{degree}'][c]
            for ids in combinations_with_replacement(range(n),degree):
                counts=Counter(ids);value=float(tensor[ids])/np.prod([factorial(k) for k in counts.values()])
                if value:
                    if modes and modes[0].metadata.get('full_scalar_in_local_reference') and all(i in lam for i in ids):continue
                    a,b=factors((i,'_'.join(['q']*k)) for i,k in counts.items())
                    grades[degree-1].append((value,a,b))
        if modes and modes[0].metadata.get('full_scalar_in_local_reference'):grades[0].append((1.,((0,f'mu_tau{c}'),),()))
        properties[f'mu{c}']=tuple(grades)
    for k in range(n):
        terms=[]
        for i,value in enumerate(character[k]):
            if value:
                a,b=factors(((i,'q'),));terms.append((float(value),a,b))
        properties[f'character{k}']=(terms,(),())
    out=root/output_name;out.mkdir(exist_ok=True)
    path=out/'complete_reference'
    identity=dict(reference_sha256=sha(root/'mixed_gf.npz'),operators_sha256=sha(root/'common_operators.npz'),
        diagonal_sha256=sha(root/'SAM_diagonal_derivatives.json'),mode_sha256=[sha(Path(p)) for p in mode_paths],
        diagonal_stretches='analytic VPT2 only; pure one-SAM contacts never promoted',
        source_linear_force_retained=True,flat_measure_scalar_retained=True,
        resonance_window_cm=resonance_window_cm,complete_acquired_kinetic=complete_kinetic,isolated_diagonal_window_cm=diagonal_window,resonance_mixing_threshold=mixing_threshold,resonance_occupation_bound=3,
        resonance_policy='existing VP2TD Liouvillian split; near-degenerate terms retained in the polyad',
        all_quadratic_potential_couplings=True,all_quadratic_kinetic_couplings=True,
        coordinate_basis='primitive local bonds, contracted periodic LAM if present, complementary curvilinear normal modes')
    if mixing_threshold is None:
        identity.pop('resonance_mixing_threshold');identity.pop('resonance_occupation_bound')
    if path.exists():
        if json.loads((out/'model_identity.json').read_text())!=identity:raise ValueError('Frozen coupled model changed')
        return path
    print('PREPARE_COUPLED_X',n,len(first),len(second),flush=True)
    with coefficient_memory_policy(8*1024**3):
        if lam:
            reference=product_reference_with_accurate_modes(tuple(frequencies[list(sam)]),modes,first,second,
                properties=properties,resonance_window_cm=resonance_window_cm)
        else:
            raw=lambda terms:coordinate_terms(n,[(v,b) for v,a,b in terms])
            p={name:GradedBosonOperator(*(raw(t) for t in grades)) for name,grades in properties.items()}
            reference=algebraic_vp2td_reference(frequencies,raw(first),raw(second),properties=p,
                resonance_window_cm=resonance_window_cm,defer_properties=True,diagonal_resonance_window_cm=diagonal_window,resonance_mixing_threshold=mixing_threshold,resonance_occupation_bound=3)
        # All diagonal SAMs are analytic in this inexpensive starting model.
        reference=protect_diagonal_stretches(reference,tuple(range(len(sam))))
        save_reference(path,reference,provenance=identity,storage='directory',include_native=False)
    save(out/'model_identity.json',identity)
    save(out/'harmonic_coupling_audit.json',dict(pairs=n*(n-1)//2,
        potential_entries_retained=sum(x['kind']=='potential' for x in harmonic),
        kinetic_entries_retained=sum(x['kind']=='kinetic' for x in harmonic),
        omitted_quadratic_entries=0,entries=harmonic,
        complete_reference_preparation_seconds=time.perf_counter()-tick,
        external_state_sums=0))
    print('COUPLED_X_SAVED',path,time.perf_counter()-tick,flush=True)
    return path


def catalogue_essential_couplings(root, definition_path):
    """Export the existing chemistry-selected ZAFF catalogue before acquisition.

    This counts physical potential coefficients, independently of the number
    of product states used later by the nuclear-motion solver.
    """
    from itertools import combinations
    from matrix_smith import (read_gic_definition_from_xyzin,
        build_eckart_constrained_gic_chart, build_primitive_b_matrix)
    from matrix_zaff.reduced_internal import hybrid_coupling_neighborhood
    require_compute_host();root=Path(root)
    data=np.load(root/'mixed_gf.npz');n=len(data['mapping'])
    definition=read_gic_definition_from_xyzin(definition_path)
    chart=build_eckart_constrained_gic_chart(definition,data['reference_A'],data['masses_amu'],
        tolerance=1e-12,max_iterations=80)
    _,first,_=chart.cartesian_jet(np.zeros(n),data['mapping'])
    primitives=tuple(definition.primitives)
    primitive_response=np.asarray(build_primitive_b_matrix(
        definition,coordinates_angstrom=data['reference_A']).rows)@first
    identity=json.loads((root/'reference_identity.json').read_text())
    local={i:tuple(a-1 for a in atoms) for i,atoms in enumerate(identity['local_bonds'])}
    supports=[];bends={}
    for i in range(n):
        atoms=set(local[i]) if i in local else set()
        angles=[]
        if i not in local:
            for primitive,value in zip(primitives,primitive_response[:,i]):
                if abs(value)<=1e-10:continue
                ids=tuple(a-1 for a in primitive.atoms);atoms.update(ids)
                if primitive.function=='A':angles.append(ids)
        supports.append(tuple(sorted(atoms)))
        if angles:bends[i]=tuple(sorted(set(angles)))
    catalog=hybrid_coupling_neighborhood(supports,bond_atoms=local,bend_memberships=bends)
    pairs=tuple(catalog['near_pairs']);triples=tuple(catalog['geminal_triples'])
    terms=[]
    for a,b in pairs:
        for x,y in ((1,2),(2,1),(1,3),(2,2),(3,1)):
            terms.append(dict(indices=[a]*x+[b]*y,degree=x+y,distinct_coordinates=2))
    terms.extend(dict(indices=list(t),degree=3,distinct_coordinates=3) for t in triples)
    out=dict(schema='matrix.zaff.chemical_coupling_inventory.v1',
        source_sha256=sha(root/'mixed_gf.npz'),definition_sha256=sha(definition_path),
        catalogue=catalog,primitive_response=primitive_response.tolist(),
        numerical_zero_tolerance=1e-10,
        numerical_zero_scope='primitive direction support only; not an anharmonic magnitude threshold',
        counts=dict(coordinates=n,all_quadratic_potential_pairs=n*(n-1)//2,
            all_quadratic_kinetic_pairs=n*(n-1)//2,
            near_coordinate_pairs=len(pairs),two_index_cubics=2*len(pairs),
            two_index_quartics=3*len(pairs),geminal_cubics=len(triples),
            total_selected_mixed_potential_coefficients=len(terms),
            omitted_two_index_pairs=n*(n-1)//2-len(pairs),
            unrestricted_distinct_cubic_triples=sum(1 for _ in combinations(range(n),3))),
        potential_terms=terms,acquired=False,source_diagonal_stretches='analytic VPT2; no variational promotion',
        selection_inputs=['molecular connectivity','declared local bond directions','primitive memberships of normal and LAM directions'],
        experimental_data_used=False,product_count_used_for_field_selection=False,
        symmetry_reduction_applied=False,
        normal_coordinate_scope='conservative inherited supports; delocalized normal directions can retain many pairs')
    save(root/'essential_coupling_inventory.json',out)
    print('ESSENTIAL_POTENTIAL_COUPLINGS',out['counts'],flush=True)
    return out


def solve_coupled_targets(root, *, maximum_selected=2048, target_modes=None,
        model_directory='harmonically_coupled_selected_polyads',window_cm=200.,maximum_quanta=3,ground_seed_threshold=None,membership_threshold=.1,resonance_expansion="targeted",guarded=False,preloaded_reference=None,energy_ceiling_cm=4500., continuation_group=None):
    """Target each GVPT2 band with the existing fixed-X selected solver.

    Windows bound candidate membership; they do not truncate the saved
    external dressing. The separate window enlargement is a control.
    """
    from itertools import combinations_with_replacement
    from dataclasses import replace
    from types import MappingProxyType
    from matrix_pdvci.algebraic import PDVCI
    from matrix_pdvci.vp2td_input import load_reference
    from complete_formamide_comparison import iterate_formamide_targets
    require_compute_host();root=Path(root);base=root/model_directory
    identity=json.loads((base/'model_identity.json').read_text());n=len(np.load(root/'mixed_gf.npz')['mapping'])
    if identity['mode_sha256']:raise ValueError('This target wrapper requires a SAM-only reference')
    gvpt2=json.loads((root/'full_gvpt2_reference.json').read_text())['rows']
    nbonds=len(json.loads((root/'reference_identity.json').read_text())['local_bonds'])
    vacuum=(0,)*n;singles=tuple(tuple(int(i==j)for i in range(n))for j in range(n))
    reference=preloaded_reference
    if reference is None:reference,_=load_reference(base/'complete_reference',use_native=False)
    domain=[vacuum,*singles]
    for degree in range(2,maximum_quanta+1):
        for ids in combinations_with_replacement(range(n),degree):
            if any(ids.count(j)>1 for j in set(ids)if j<nbonds):continue
            if sum(reference.frequencies_cm[j]for j in ids)>=energy_ceiling_cm:continue
            state=[0]*n
            for j in ids:state[j]+=1
            domain.append(tuple(state))
    energies=reference.energy_values(domain)-reference.energy_values((vacuum,))[0]
    common_ground=()
    if ground_seed_threshold is not None:
        first=reference.generator_first.connected_column(vacuum)
        second=reference.generator_second.connected_column(vacuum)
        common_ground=tuple(s for s in domain if max(abs(first.get(s,0)),abs(second.get(s,0)))>=ground_seed_threshold)
    print('COMMON_GROUND_SEED',len(common_ground),ground_seed_threshold,flush=True)
    targets=tuple(range(n))if target_modes is None else tuple(target_modes)
    summary=[]
    for target in targets:
        center=gvpt2[target]['fundamental_cm'];mask=(abs(energies-center)<=window_cm);mask[0]=True
        allowed=tuple(dict.fromkeys([*(s for s,keep in zip(domain,mask)if keep),*common_ground]));allowed_set=set(allowed)
        raw=reference.bare_properties[f'character{target}'].zero
        weights=abs(raw.matrix((vacuum,*singles)).toarray()[0,1:])**2
        eligible=[j for j,s in enumerate(singles)if s in allowed_set]
        if not eligible:raise ValueError('No character seed in the declared GVPT2 target window')
        seed=singles[max(eligible,key=lambda j:weights[j])];seed_states=(vacuum,seed)
        properties={name:reference.properties[name]for name in ('mu0','mu1','mu2',f'character{target}')}
        ref=replace(reference,properties=MappingProxyType(properties),bare_properties=MappingProxyType({name:reference.bare_properties[name]for name in properties}))
        for name in ('protected_stretch_modes','diagonal_protection_version'):
            if hasattr(reference,name):object.__setattr__(ref,name,getattr(reference,name))
        group=f'target_windows_Q{maximum_quanta}_reference_ground'
        if membership_threshold is not None:group+=f'_membership{membership_threshold:g}'
        if resonance_expansion!='recursive':group+='_'+resonance_expansion
        if guarded:group+='_guarded'
        if energy_ceiling_cm != 4500.:group+=f'_E{energy_ceiling_cm:g}'
        out=base/group/f'W{window_cm:g}'/f'mode{target+1:02d}';out.mkdir(parents=True,exist_ok=True)
        plan=dict(input_sha256=sha(base/'model_identity.json'),target_modes=[target],
            candidate_policy='GVPT2-centered fixed target and ground windows',candidate_energy_ceiling_cm=energy_ceiling_cm,
            target_center_cm=center,window_halfwidth_cm=window_cm,maximum_total_SAM_quanta=maximum_quanta,
            fixed_reference_ground=True,resonance_membership_threshold=membership_threshold,resonance_expansion=resonance_expansion,common_ground_seed_threshold=ground_seed_threshold,common_ground_seed_products=len(common_ground),
            local_factor_count=0,stretch_sam_modes=list(range(nbonds)),maximum_stretch_occupation=1,
            minimum_relative_character=.5,promotion_batch=16,frequency_tolerance_cm=.2,intensity_relative_tolerance=.01,
            source_X_rebuilt=False,external_state_sums=0,diagonal_stretching_ladders_promoted=False,
            remaining_controls=['independent target-window enlargement','electronic field and response approximation'])
        if membership_threshold is None:plan.pop('resonance_membership_threshold')
        if resonance_expansion=='recursive':plan.pop('resonance_expansion')
        if guarded:plan.update(minimum_relative_increment=.5,promotion_fraction=.5,window_continuation=True)
        checkpoint=out/'mixed_refinement.json';states=tuple(dict.fromkeys((*seed_states,*common_ground)));history=[];last=None;elapsed=0.;frame=None
        if checkpoint.exists():
            previous=json.loads(checkpoint.read_text())
            if {k:v for k,v in previous['provenance'].items()if k!='targeted_eigenpairs'}!=plan:raise ValueError('Incompatible saved target-window plan')
            if guarded and previous['declared_selection_domain_exhausted'] and previous['resource_budget_exhausted']:
                with np.load(out/'mixed_refinement_solution.npz') as z:
                    if set(map(tuple,z['states'])) != allowed_set:raise ValueError('Saved domain-exhaustion certificate fails')
                previous['resource_budget_exhausted']=False
                save(checkpoint,previous)
            if previous['selected_converged']or previous['declared_selection_domain_exhausted']:
                summary.append(dict(mode=target+1,record=str(checkpoint)));continue
            with np.load(out/'mixed_refinement_solution.npz')as z:
                states=tuple(map(tuple,z['states']));frame=(z['states'],z['vectors'][:,z['tracked_roots']])
            history=previous['history'];last=(np.array(history[-1]['origins_cm']),np.array(history[-1]['intensities_km_mol']));elapsed=previous['nuclear_seconds']
        if guarded and not checkpoint.exists():
            # Continue the SAME target vector across nested candidate windows.
            previous=[]
            for path in (base/group).glob(f'W*/mode{target+1:02d}/mixed_refinement.json'):
                width=float(path.parents[1].name[1:])
                if width>=window_cm:continue
                record=json.loads(path.read_text())
                if record['selected_converged'] or record['declared_selection_domain_exhausted']:previous.append((width,path,record))
            if not previous and continuation_group is not None:
                for path in (base/continuation_group).glob(f'W*/mode{target+1:02d}/mixed_refinement.json'):
                    record=json.loads(path.read_text())
                    prior=record['provenance']
                    if (prior['input_sha256'] == plan['input_sha256']
                            and prior['target_modes'] == plan['target_modes']
                            and prior['fixed_reference_ground'] == plan['fixed_reference_ground']
                            and (record['selected_converged'] or record['declared_selection_domain_exhausted'])):
                        previous.append((float(path.parents[1].name[1:]),path,record))
            if previous:
                _,path,record=max(previous,key=lambda item:item[0])
                with np.load(path.with_name('mixed_refinement_solution.npz')) as z:
                    states=tuple(map(tuple,z['states']));frame=(z['states'],z['vectors'][:,z['tracked_roots']])
                if not set(states)<=allowed_set:raise ValueError('Nested continuation changed physical candidate membership')
                prior=record['history'][-1];last=(np.array(prior['origins_cm']),np.array(prior['intensities_km_mol']))
        if guarded:maximum_selected=len(allowed)
        tick=time.perf_counter();solver=PDVCI(ref,states,max_states=maximum_selected,resonance_domain=allowed,resonance_coupling_tolerance_cm=1e-8,fixed_normal_form_states=(vacuum,),resonance_membership_threshold=membership_threshold,resonance_expansion=resonance_expansion,resonance_seed_states=seed_states)
        solver.projected_operator_cache_bytes=256*1024**2
        print('GVPT2_TARGET_WINDOW',target+1,center,len(allowed),len(solver.states),flush=True)
        runtime_plan=dict(plan,targeted_eigenpairs=True) if guarded else plan
        record=iterate_formamide_targets(ref,solver,seed_states,allowed,out,runtime_plan,maximum_selected,
            history,last,0,elapsed,tick,True,target_modes=(target,),tracking_frame=frame,compact_moments=True)
        summary.append(dict(mode=target+1,record=str(checkpoint),selected_converged=record['selected_converged']))
        print('TARGET_WINDOW_COMPLETE',target+1,record['history'][-1]['origins_cm'],flush=True)
    save(base/group/f'W{window_cm:g}'/'summary.json',dict(targets=summary,complete=len(summary)==len(targets),window_halfwidth_cm=window_cm))
    return summary


def qualify_periodic_reference():
    """Contract the acquired torsional fit with the full geometric metric.

    Existing chart, metric, Fourier-DVR and operator owners do all numerical
    work. Geometry-only grid refinement never requests electronic points.
    """
    from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,evaluate_gic_values
    from matrix_chem.geometry_alignment import rotation_matrix_from_vector
    from matrix_smith.curvilinear_tunneling import mass_eckart_align
    from matrix_dvr.anchored_periodic_eg import AnchoredPeriodicEG
    from matrix_rovib.lam_rotation import LAMRotationSurface,prepare_lam_rotation_workspace,primitive_momentum_operators
    from matrix_pdvci.basis import ContractedModeBasis,_word_operators
    from matrix_pdvci import save_mode_archive
    from matrix_gaussian.anharmonic_dipole import read_gaussian_anharmonic_dipole
    require_compute_host();root=ROOT;data=np.load(root/'mixed_gf.npz');xyz=data['reference_A'];mapping=data['mapping'];masses=data['masses_amu']
    definition=read_gic_definition_from_xyzin(DEFINITION);identity=json.loads((root/'reference_identity.json').read_text());lam_index=len(identity['local_bonds'])
    model=AnchoredPeriodicEG.from_dict(json.loads((root/'torsion_fit/periodic_surface.json').read_text()))
    result=json.loads((root/'torsion_fit/analytic_surface_result.json').read_text())
    if result['status']!='fit_validated' or not result['torque_gate_passed']:raise ValueError('Unqualified acquired torsion')
    axis=xyz[1]-xyz[0];axis/=np.linalg.norm(axis);moving=identity['local_torsion'][-1]-1
    trial=xyz.copy();trial[moving]=xyz[1]+(xyz[moving]-xyz[1])@rotation_matrix_from_vector(.001*axis)
    v0=evaluate_gic_values(definition,coordinates_angstrom=xyz)
    sign=np.sign((np.linalg.inv(mapping)@(evaluate_gic_values(definition,coordinates_angstrom=trial)-v0))[lam_index])
    response=read_gaussian_anharmonic_dipole(root/'gvpt2_standard/state.fchk')
    v=response['displacements_qmw'];mass=np.repeat(masses,3);d1=response['first_qmw'];d2=response['second_qmw'];d3=np.nan_to_num(response['third_qmw'],nan=0.)
    previous=None;history=[];out=root/'periodic_complete_metric';out.mkdir(exist_ok=True)
    for size in (63,95):
        tick=time.perf_counter();cache=out/f'geometry_N{size}.npz';angles=np.arange(size)*2*np.pi/size
        if cache.exists():
            z=np.load(cache);g=z['g_tau_cm'];scalar=z['scalar_cm'];dipole=z['dipole_au']
        else:
            g=[];scalar=[];dipole=[]
            for j,angle in enumerate(angles):
                x=xyz.copy();x[moving]=xyz[1]+(xyz[moving]-xyz[1])@rotation_matrix_from_vector(sign*angle*axis)
                x=mass_eckart_align(x,xyz,masses)
                chart=build_eckart_constrained_gic_chart(definition,x,masses,tolerance=1e-12,max_iterations=80)
                metric=prepare_geometric_kinetic(chart,mapping,masses)
                g.append(metric['g0'][lam_index,lam_index]);scalar.append(metric['scalar_cm'])
                qm=v@(mass*((x-xyz)/BOHR).ravel())
                dipole.append(d1@qm+.5*np.einsum('aij,i,j->a',d2,qm,qm)+np.einsum('aijk,i,j,k->a',d3,qm,qm,qm)/6)
                if j%16==0:print('PERIODIC_GEOMETRY',size,j,flush=True)
            g=np.array(g);scalar=np.array(scalar);dipole=np.array(dipole)
            if min(g)<=0:raise ValueError('Nonpositive torsional kinetic coefficient')
            np.savez(cache,angles=angles,g_tau_cm=g,scalar_cm=scalar,dipole_au=dipole)
        surface=LAMRotationSurface(coordinates=(angles,),potential_MHz=model.evaluate(angles)*29979.2458,
            F_MHz=(.5*g*29979.2458)[:,None,None],rho=np.zeros((size,3,1)),R_MHz=np.broadcast_to(np.eye(3),(size,3,3)).copy(),
            periodic=(True,),geometric_potential_MHz=scalar*29979.2458,labels=('primitive CO torsion',))
        basis=prepare_lam_rotation_workspace(surface,lam_state_count=24,primitive_basis='fourier').basis
        levels=basis.energies_MHz/29979.2458;u=basis.vectors;p=primitive_momentum_operators(surface)[0];q=np.diag(np.sin(angles));keep=len(levels)
        operators={'identity':np.eye(keep),'h1d_cm':np.diag(levels)}
        operators.update({k:u.conj().T@w@u for k,w in _word_operators(q,p).items()})
        for degree in range(1,5):operators[f'q{degree}']=u.conj().T@(np.sin(angles)[:,None]**degree*u)
        for k in range(3):operators[f'mu_tau{k}']=u.conj().T@(dipole[:,k,None]*u)
        mode=ContractedModeBasis(label='methanol periodic torsion',basis_kind='periodic full-metric DVR',energies_cm=levels,
            active_size=keep,virtual_size=keep,primitive_dimension=size,operators=operators,
            metadata=dict(fit_sha256=sha(root/'torsion_fit/periodic_surface.json'),coordinate='tau',interaction_q='sin(tau)',
                full_scalar_in_local_reference=True,kinetic_scope='full inverse metric along acquired torsion; local flat-measure scalar',
                dipole_scope='same printed Cartesian cubic response evaluated along periodic geometry'))
        save_mode_archive(out/f'mode_N{size}.npz',mode)
        common=min(len(levels),0 if previous is None else len(previous))
        change=None if previous is None else float(max(abs((levels[:common]-levels[0])-(previous[:common]-previous[0]))))
        history.append(dict(primitive_size=size,levels_cm=levels.tolist(),maximum_gap_change_cm=change,seconds=time.perf_counter()-tick,
            g_tau_range_cm=[float(min(g)),float(max(g))],scalar_range_cm=[float(min(scalar)),float(max(scalar))]))
        np.savez(out/f'vectors_N{size}.npz',angles=angles,vectors=u,levels_cm=levels)
        previous=levels;print('PERIODIC_METRIC_CONTRACTION',history[-1],flush=True)
    save(out/'convergence.json',dict(history=history,passed=history[-1]['maximum_gap_change_cm']<1e-4,
        new_electronic_points=0,full_molecular_intensity_accepted=False))
    return out/'mode_N95.npz'

def solve_shared_coupled_targets(root, *, maximum_total_quanta=2, maximum_selected=2048,model_directory="harmonically_coupled",resonance_numerical_zero_cm=1e-8,target_states=None,number_local_stretches=None,energy_ceiling_cm=4500.,continuation_directory=None,output_directory=None,resonance_membership_threshold=None,resonance_expansion="recursive",promotion_fraction=0.,minimum_relative_increment=0.,targeted_eigenpairs=False):
    """Bound resonance membership; reuse the existing shared-target selector."""
    from itertools import combinations_with_replacement
    from matrix_pdvci.algebraic import PDVCI
    from matrix_pdvci.vp2td_input import load_reference
    from complete_formamide_comparison import iterate_formamide_targets
    require_compute_host();root=Path(root);tick=time.perf_counter()
    base=root/model_directory
    json.loads((base/'model_identity.json').read_text())
    n=len(np.load(root/'mixed_gf.npz')['mapping'])
    path=base/'complete_reference'
    if not path.exists() and path.with_suffix('.npz').exists():path=path.with_suffix('.npz')
    reference,_=load_reference(path,use_native=False,properties=[f'mu{i}'for i in range(3)]+[f'character{i}'for i in range(n)])
    nlocal=int(hasattr(reference,'lam_energies_cm') or hasattr(reference,'local_energies_cm'))
    nsam=len(reference.frequencies_cm)
    nbonds=(len(json.loads((root/'reference_identity.json').read_text())['local_bonds'])
            if number_local_stretches is None else int(number_local_stretches))
    effective_n=nlocal+nsam
    targets=tuple(map(tuple,target_states))if target_states is not None else tuple([(0,)*effective_n]+
        ([(1,)+(0,)*nsam]if nlocal else [])+[(0,)*nlocal+tuple(int(i==j)for i in range(nsam))for j in range(nsam)])
    if len(targets)!=n+1 or any(len(state)!=effective_n for state in targets):raise ValueError('One physical character per declared target and the vacuum are required')
    if nlocal and hasattr(reference,'local_energies_cm'):
        # One finite factor: exact identity contraction into the existing
        # matrix/SAM representation. Saved X and both generators are reused.
        from matrix_pdvci.product_algebraic import contract_product_polynomial
        from matrix_pdvci.mixed_algebraic import MixedVP2TDReference
        from matrix_pdvci.algebraic import GradedBosonOperator,DeferredPropertyTransformations
        from types import MappingProxyType
        old=reference;rotation=np.eye(len(old.local_energies_cm[0]));workspace={}
        project=lambda p:contract_product_polynomial(p,rotation,workspace=workspace)
        bare=GradedBosonOperator(*(project(p)for p in old.bare.components))
        normal=GradedBosonOperator(*(project(p)for p in old.transformed.components))
        s1=project(old.generator_first);s2=project(old.generator_second)
        props={name:GradedBosonOperator(*(project(p)for p in grades.components))for name,grades in old.bare_properties.items()}
        reference=MixedVP2TDReference(old.frequencies_cm,old.local_energies_cm[0],bare,normal,s1,s2,
            DeferredPropertyTransformations(props,s1,s2),old.resonance_window_cm,old.preparation_seconds,MappingProxyType(props))
        for name in ('protected_stretch_modes','diagonal_protection_version'):
            if hasattr(old,name):object.__setattr__(reference,name,getattr(old,name))
    e0=reference.energy_values((targets[0],))[0];domain=set(targets)
    for degree in range(maximum_total_quanta+1):
        for indices in combinations_with_replacement(range(nsam),degree):
            if any(indices.count(j)>1 for j in set(indices)if j<nbonds):continue
            sam=[0]*nsam
            for j in indices:sam[j]+=1
            for local in range(len(reference.lam_energies_cm)if nlocal else 1):
                state=((local,)if nlocal else ())+tuple(sam)
                if reference.energy_values((state,))[0]-e0<energy_ceiling_cm:domain.add(state)
    domain=tuple(sorted(domain))
    plan=dict(input_sha256=sha(base/'model_identity.json'),
        candidate_policy='fixed occupation-limited connected target domain',candidate_energy_ceiling_cm=energy_ceiling_cm,
        maximum_total_SAM_quanta=maximum_total_quanta,resonance_numerical_zero_cm=resonance_numerical_zero_cm,maximum_stretch_occupation=1,local_factor_count=nlocal,
        stretch_sam_modes=list(range(nbonds)),minimum_relative_character=.5,promotion_batch=32,
        frequency_tolerance_cm=.2,intensity_relative_tolerance=.01,
        source_X_rebuilt=False,external_state_sums=0,diagonal_stretching_ladders_promoted=False,
        all_quadratic_potential_couplings=True,all_quadratic_kinetic_couplings=True,
        remaining_controls=['complete acquired kinetic derivatives','independent response representation','electronic/PES approximation'])
    if resonance_membership_threshold is not None:plan['resonance_membership_threshold']=resonance_membership_threshold
    if resonance_expansion!='recursive':plan['resonance_expansion']=resonance_expansion
    if promotion_fraction:plan['promotion_fraction']=promotion_fraction
    if minimum_relative_increment:plan['minimum_relative_increment']=minimum_relative_increment
    if targeted_eigenpairs:plan['targeted_eigenpairs']=True
    predecessor=None
    if continuation_directory is not None:
        predecessor=Path(continuation_directory)
        previous=json.loads((predecessor/'mixed_refinement.json').read_text())
        for key in ('input_sha256','maximum_stretch_occupation','local_factor_count','stretch_sam_modes','resonance_numerical_zero_cm'):
            if previous['provenance'][key]!=plan[key]:
                raise ValueError(f'Continuation must preserve the Hamiltonian and target domain policy: {key}')
        for key in ('resonance_membership_threshold','resonance_expansion'):
            if previous['provenance'].get(key)!=plan.get(key):raise ValueError(f'Continuation must preserve its selection rule: {key}')
        if previous['provenance']['candidate_energy_ceiling_cm']>energy_ceiling_cm:
            raise ValueError('A continuation cannot reduce the candidate energy ceiling')
        plan['continuation_solution_sha256']=sha(predecessor/'mixed_refinement_solution.npz')
    output=(Path(output_directory)if output_directory is not None else base/(f'shared_Q{maximum_total_quanta}'+('_clean_closure'if resonance_numerical_zero_cm else '')+('_tracked'if predecessor is not None else '')));output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'mixed_refinement.json';states=targets;history=[];last=None;elapsed=0.;frame=None
    if checkpoint.exists():
        record=json.loads(checkpoint.read_text())
        if record['provenance']!=plan:raise ValueError('Preserve incompatible target checkpoint')
        if record['selected_converged']or record.get('declared_selection_domain_exhausted'):return record
        with np.load(output/'mixed_refinement_solution.npz')as z:
            states=tuple(map(tuple,z['states']));frame=(z['states'],z['vectors'][:,z['tracked_roots']])
        history=record['history'];last=(np.array(history[-1]['origins_cm']),np.array(history[-1]['intensities_km_mol']));elapsed=record['nuclear_seconds']
    elif predecessor is not None:
        with np.load(predecessor/'mixed_refinement_solution.npz')as z:
            previous_states=tuple(map(tuple,z['states']))
            if not set(previous_states)<=set(domain):raise ValueError('The continuation domain must contain the preceding selected space')
            states=tuple(sorted(set(targets)|set(previous_states)))
            frame=(z['states'].copy(),z['vectors'][:,z['tracked_roots']].copy())
        row=previous['history'][-1]
        last=(np.array(row['origins_cm']),np.array(row['intensities_km_mol']))
        elapsed=previous['nuclear_seconds']
    solver=PDVCI(reference,states,max_states=maximum_selected,resonance_domain=domain,
        resonance_coupling_tolerance_cm=resonance_numerical_zero_cm,
        resonance_membership_threshold=resonance_membership_threshold,
        resonance_expansion=resonance_expansion,resonance_seed_states=targets)
    solver.projected_operator_cache_bytes=2*1024**3
    print('SHARED_BOUNDED_REFERENCE',n,len(domain),len(solver.states),flush=True)
    return iterate_formamide_targets(reference,solver,targets,domain,output,plan,maximum_selected,
        history,last,0,elapsed,tick,True,target_modes=tuple(range(n)),tracking_frame=frame,compact_moments=True)


def acquire_shared_gradient_start(molecule, *, workers=2):
    """Acquire axial native gradients, reusing geometry-identical electronic jobs."""
    from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
    from matrix_architect.reduced_internal_protocol import shared_gradient_starting_field
    from complete_formamide_comparison import run_formamide_gradient_points
    from matrix_chem.topology.elements import atomic_symbol
    host=require_compute_host()
    if molecule not in ('formamide','methanol'):raise ValueError('Declared electronic molecular adapter required')
    parent=Path('docs/science')/(molecule+'_reduced_202611'+('22' if molecule=='formamide' else '23'))/'oracle'
    base=parent/('harmonic_baseline' if molecule=='formamide' else 'xh_local')
    root=parent/('shared_gradient_local_LAM_start'if molecule=='formamide'else'shared_gradient_start');root.mkdir(exist_ok=True)
    data=np.load(base/'mixed_gf.npz');xyz=data['reference_A'];masses=data['masses_amu'];n=len(data['mapping'])
    if molecule=='formamide':
        origin=Path.home()/'morpheus_fam/IR_FAM_20261024'
        definition_path=origin/'DVR_NH2/smith.xyzin'
        original=np.load(origin/'DVR_NH2/chart.npz');source=original['sonic_displacement_per_q']
        native=np.load(origin/'DVR_three_H/native_modal_source_3D.npz');zero=np.argmin(np.linalg.norm(native['q'],axis=1))
        e0=float(native['energy_hartree'][zero]);g_source=native['gradient_hartree_per_q'][zero]@np.linalg.inv(source)
        from matrix_architect.reduced_internal_protocol import preserve_declared_local_acquisition_axes
        inverse_native=preserve_declared_local_acquisition_axes(np.eye(n),(source@data['mapping'])[:,[5,6,7]],(9,10,11),protected_rows=np.eye(n)[:5])
        symbols=('C','O','N','H','H','H')
    else:
        from matrix_gaussian.fchk import read_gaussian_fchk
        from matrix_smith import build_primitive_b_matrix
        raw=read_gaussian_fchk(FCHK);definition_path=DEFINITION;source=np.eye(n)
        definition=read_gic_definition_from_xyzin(definition_path)
        chart=build_eckart_constrained_gic_chart(definition,xyz,masses,tolerance=1e-12,max_iterations=80)
        b=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=xyz).rows)
        j=np.linalg.solve(np.vstack((b,chart.rigid_constraint_rows)),np.vstack((np.eye(n),np.zeros((6,n)))))
        primitive=np.asarray(build_primitive_b_matrix(definition,coordinates_angstrom=xyz).rows)@j
        bonds=[i for i,p in enumerate(definition.primitives) if p.function=='R']
        # The existing ESALC bend/torsion rows remain unchanged; only the
        # symmetry-combined distance block is replaced by individual distances.
        native_rows=np.vstack((primitive[bonds],np.eye(n)[len(bonds):]))
        inverse_native=np.linalg.inv(native_rows)
        e0=float(raw.total_energy_hartree);g_source=raw.cartesian_gradient_hartree_per_bohr.reshape(-1)@j/BOHR
        symbols=tuple(atomic_symbol(int(z))for z in raw.atomic_numbers)
        origin=Path.home()/'morpheus_fam/IR_FAM_20261024'
    definition=read_gic_definition_from_xyzin(definition_path)
    chart=build_eckart_constrained_gic_chart(definition,xyz,masses,tolerance=1e-12,max_iterations=80)
    to_mixed=np.linalg.solve(inverse_native,source@data['mapping'])
    force=g_source@inverse_native
    cfg=dict(reference_A=xyz,masses_amu=masses,sonic_displacement_per_q=np.eye(n),symbols=symbols,
             molecule_name=molecule+' shared-gradient starting field',maximum_concurrent_jobs=workers)
    old=[]
    for path in (base/'acquired.json',base/'LAM_source_acquired.json',base/'wagging_domain_acquired.json',parent/'shared_gradient_start/acquired.json'):
        if not path.exists() or path.parent.resolve()==root.resolve():continue
        for row in json.loads(path.read_text())['results']:
            fchk=path.parent/row['id']/'state.fchk'
            if fchk.exists():old.append((np.asarray(row['geometry_A']),str(fchk.resolve())))
    points=[]
    for i in range(n):
        for k in (-2,-1,1,2):
            q=np.zeros(n);q[i]=k*.01
            geom=chart.geometry_at_displacement_angstrom(inverse_native@q)
            row=dict(id=f'native{i:02d}_{k:+d}',mixed_q=q.tolist(),geometry_A=geom.tolist(),role='native_axial_gradient')
            for x,fchk in old:
                if np.max(abs(x-geom))<1e-8:row['reuse_fchk_path']=fchk;break
            points.append(row)
    plan=dict(schema='matrix.shared_gradient_start.v3',host=host,molecule=molecule,points=points,
              native_to_source=inverse_native.tolist(),native_to_mixed=to_mixed.tolist(),
              reference_energy_hartree=e0,reference_gradient=force.tolist(),
              displaced_hessians=0,maximum_concurrent_jobs=workers,threads_per_job=8,memory_GB_per_job=64,
              planned_new_jobs=sum('reuse_fchk_path'not in p for p in points),reused_jobs=sum('reuse_fchk_path'in p for p in points))
    digest=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    path=root/'acquisition_plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Preserve the previous native acquisition identity')
    save(path,plan);print('SHARED_GRADIENT_PLAN',molecule,plan['planned_new_jobs'],plan['reused_jobs'],flush=True)
    rows=run_formamide_gradient_points(root,points,cfg,chart,definition,inverse_native,origin,digest)
    save(root/'acquired.json',dict(plan_sha256=digest,results=rows))
    matched=root/'matched_reference';matched.mkdir(exist_ok=True)
    zero=dict(id='native_zero',mixed_q=np.zeros(n).tolist(),geometry_A=xyz.tolist(),role='same_settings_reference_gradient')
    anchor=run_formamide_gradient_points(matched,[zero],cfg,chart,definition,inverse_native,origin,
        hashlib.sha256((digest+'same-settings-reference-gradient.v1').encode()).hexdigest())[0]
    original_force=force.copy();force=np.asarray(anchor['gradient_hartree_per_mixed_q'])
    save(root/'matched_reference_audit.json',dict(original_reference_force=original_force,matched_reference_force=force,
        maximum_difference_hartree=float(max(abs(force-original_force))),energy_hartree=anchor['energy_hartree'],
        source_reference_record=anchor,production_requires_matched_reference=True))
    field=shared_gradient_starting_field([p['mixed_q']for p in rows],[p['gradient_hartree_per_mixed_q']for p in rows],
              reference_gradient=force,displacement_to_mixed=to_mixed)
    arrays={k:v for k,v in field.items()if isinstance(v,np.ndarray)}
    np.savez(root/'starting_field_matched_reference.npz',**arrays,displacement_to_mixed=to_mixed,native_to_source=inverse_native)
    save(root/'field_audit_matched_reference.json',{k:v for k,v in field.items()if not isinstance(v,np.ndarray)})
    print('SHARED_GRADIENT_FIELD_READY',molecule,flush=True)


def prepare_shared_gradient_increment(molecule, *, periodic_transverse=False):
    """Transport the acquired field into the saved complete-X reference.

    Reuses product/matrix algebra, protected local diagonals, the converged
    DVR contraction and geometric operators. No external state sums occur.
    """
    from itertools import combinations_with_replacement
    from collections import Counter
    from math import factorial
    from matrix_pdvci import load_mode_archive
    from matrix_pdvci.product_algebraic import (product_coordinate_terms,contract_product_polynomial,
        _product_resonance_split,update_product_reference)
    from matrix_pdvci.vp2td_input import load_reference,save_reference
    from matrix_pdvci.runtime import coefficient_memory_policy
    require_compute_host();start=time.perf_counter()
    parent=Path('docs/science')/(molecule+'_reduced_202611'+('22'if molecule=='formamide'else'23'))/'oracle'
    root=parent/('shared_gradient_local_LAM_start'if molecule=='formamide'else'shared_gradient_start');data=np.load(parent/('harmonic_baseline'if molecule=='formamide'else'xh_local')/'mixed_gf.npz')
    field_path=root/'starting_field_matched_reference.npz'
    if not field_path.exists():raise ValueError('Acquire the same-settings reference gradient before constructing the new field')
    field=np.load(field_path);n=len(data['mapping'])
    if molecule=='formamide':
        base=parent/'harmonic_baseline';sam=(0,1,2,3,4,8,9,10,11);lam=(5,6,7);local_diagonal=set(range(5))|set(lam)
        source,=tuple((parent/'complete_kinetic_quadratic/K48').glob('complete_reference_*.npz'))
        old,provenance=load_reference(source,use_native=False)
        modes=tuple(load_mode_archive(Path(c['mode_archive']))for c in json.loads((base/'LAM_contraction.json').read_text())['cases'])
        cache=Path(provenance['mixed_increment']['coupled_DVR_cache']);saved=np.load(cache);rotation=saved['vectors'][:,:48];workspace={}
        project=lambda p:contract_product_polynomial(p,rotation,workspace=workspace)
        inv=np.linalg.inv(data['mapping']);raw=np.load(parent/'full_metric.npz');reorder=np.argsort((0,2,3,1,4,5,6,7,8,9,10,11))
        g1=np.einsum('ia,jb,abc,ck->ijk',inv,inv,raw['g1'][np.ix_(reorder,reorder,reorder)],data['mapping'],optimize=True)
    else:
        base=parent/'xh_local';nbonds=len(json.loads((base/'reference_identity.json').read_text())['local_bonds']);lam=(nbonds,);sam=tuple(i for i in range(n)if i not in lam);local_diagonal=set(range(nbonds))|set(lam)
        source=base/'periodic_coupled/complete_reference';old,provenance=load_reference(source,use_native=False)
        modes=(load_mode_archive(base/'periodic_complete_metric/mode_N95.npz'),)
        project=lambda p:p;g1=np.load(base/'common_operators.npz')['g1']
    def factors(ids):
        local=[];normal=[]
        for i,word in ids:(local if i in lam else normal).append(((lam if i in lam else sam).index(i),word))
        return tuple(local),tuple(normal)
    diagonal=json.loads((base/'SAM_diagonal_derivatives.json').read_text());old_diag={r['index']:r['f3_hartree']for r in diagonal}
    first=[];inventory=[]
    for degree,tensor in ((2,field['f2_mixed']-data['f2']),(3,field['f3_mixed'])):
        for ids in combinations_with_replacement(range(n),degree):
            support=set(ids)
            if len(support)==1 and next(iter(support))in local_diagonal:continue # fitted local profiles replace their Taylor terms
            counts=Counter(ids);value=float(tensor[ids])
            if degree==3 and len(support)==1:value-=old_diag[next(iter(support))]
            value*=CM/np.prod([factorial(k)for k in counts.values()])
            if abs(value)<1e-8:continue # geometric/electronic finite-difference precision, not a chemical filter
            a,b=factors((i,'_'.join('q'*k))for i,k in counts.items());first.append((value,a,b))
            inventory.append(dict(indices=ids,degree=degree,coefficient_cm=value))
    dterms=[]
    for r in diagonal:
        i=r['index'];a,b=factors(((i,'q_q_q'),));dterms.append((CM*r['f3_hartree']/6,a,b))
        a,b=factors(((i,'p_q_p'),));dterms.append((.5*float(g1[i,i,i]),a,b))
    periodic_identity={}
    if periodic_transverse:
        if molecule!='methanol' or len(lam)!=1:raise ValueError('One declared periodic LAM and its transverse gradient scan are required')
        from dataclasses import replace
        from matrix_architect.reduced_internal_protocol import fit_periodic_transverse_gradients
        scan=json.loads((base/'acquired.json').read_text())['results']
        scan=[r for r in scan if r['id'].startswith('torsion_')]
        angle=np.array([r['mixed_q'][lam[0]]for r in scan])
        gradient=CM*np.asarray([r['gradient_hartree_per_mixed_q']for r in scan])[:,sam]
        anchor=CM*field['force_mixed'][list(sam)]
        first_jet=CM*field['f2_mixed'][list(sam),lam[0]]
        second_jet=CM*field['f3_mixed'][list(sam),lam[0],lam[0]]
        held=np.array([r['role']=='torsion_validation'for r in scan])
        models,audits=fit_periodic_transverse_gradients(angle,gradient,
            reference_gradient=anchor,reference_first=first_jet,reference_second=second_jet,
            validation_mask=held,fourier_degree=5,maximum_gradient_error=2.)
        fitroot=root/'periodic_transverse_fit';fitroot.mkdir(exist_ok=True)
        save(fitroot/'force_surfaces.json',dict(source_sha256=sha(base/'acquired.json'),
            models=[m.to_dict()for m in models],audits=audits,
            transverse_indices=sam,held_out_indices=np.flatnonzero(held),
            force_units='cm-1 per dimensionless transverse mixed coordinate',
            new_electronic_points=0,reference_twojet_exact=True))
        z=np.load(base/'periodic_complete_metric/vectors_N95.npz')
        q=z['angles'];u=z['vectors'];operators=dict(modes[0].operators)
        for j,(i,model)in enumerate(zip(sam,models)):
            word=f'periodic_force_{i}'
            delta=model.evaluate(q)-anchor[j]-first_jet[j]*np.sin(q)-.5*second_jet[j]*np.sin(q)**2
            operators[word]=u.conj().T@(delta[:,None]*u)
            first.append((1.,((0,word),),((j,'q'),)))
            inventory.append(dict(indices=[i,lam[0]],degree='nonpolynomial',coefficient_cm=1.,operator_word=word))
        modes=(replace(modes[0],operators=operators),)
        periodic_identity=dict(periodic_transverse_force_fit_sha256=sha(fitroot/'force_surfaces.json'),
            periodic_transverse_reference_twojet_preserved=True)
    out=root/('coupled_periodic_matched'if periodic_transverse else 'coupled_matched');out.mkdir(exist_ok=True);path=out/'complete_reference.npz'
    identity=dict(input_sha256=sha(field_path),saved_reference_sha256=sha(source if source.is_file()else source/'reference.json'),
        reused_X=True,external_state_sums=0,protected_diagonal_profiles_unchanged=True,
        all_native_one_two_index_cubics=True,all_transformed_cubics_retained=True,
        all_acquired_kinetic_terms_retained=True,field_families=inventory,
        reference_denominators_unchanged=True,new_interaction_resonance_window_cm=200.,diagonal_profile_subtraction='local fitted U replaces its native quadratic/cubic Taylor terms',
        nuclear_coordinate_reference='same declared local-normal frame as the comparison controls',
        model='shared native gradient starting field with reused complete perturbative X',**periodic_identity)
    identity=json.loads(json.dumps(identity))
    if path.exists():
        saved=json.loads((out/'model_identity.json').read_text())
        legacy_metadata=source.parent/'model_identity.json'
        if legacy_metadata.exists() and saved.get('saved_reference_sha256')==sha(legacy_metadata):
            identity['saved_reference_sha256']=saved['saved_reference_sha256']
        if any(saved.get(k)!=v for k,v in identity.items()):raise ValueError('The saved starting-field reference belongs to another acquisition')
        return path
    prior=root/'coupled/complete_reference.npz'
    prior_identity=root/'coupled/model_identity.json'
    reuse=False
    if not periodic_transverse and old.resonance_window_cm==200. and prior.exists() and prior_identity.exists():
        previous=json.loads(prior_identity.read_text())
        reuse=(previous.get('input_sha256')==identity['input_sha256'] and previous.get('field_families')==identity['field_families'])
    print('STARTING_FIELD_INCREMENT',molecule,len(first),'reuse_qualified_window',reuse,flush=True)
    if reuse:
        import shutil
        shutil.copy2(prior,path)
        identity['increment_preparation_seconds']=json.loads(prior_identity.read_text())['increment_preparation_seconds']
        save(out/'model_identity.json',identity)
    with coefficient_memory_policy(8*1024**3):
        if not reuse:

            product=product_coordinate_terms(old.frequencies_cm,modes,first)
            diagonal_operator=product_coordinate_terms(old.frequencies_cm,modes,dterms)
            _,d1=_product_resonance_split(diagonal_operator,old.frequencies_cm,tuple(tuple(m.energies_cm)for m in modes),old.resonance_window_cm)
            a=project(product);d1=project(d1);b=a.commutator(d1)
            new=update_product_reference(old,a,b,defer_properties=True,increment_resonance_window_cm=200.)
            identity['increment_preparation_seconds']=time.perf_counter()-start
            save_reference(path,new,provenance=identity,include_native=False)
    save(out/'model_identity.json',identity);print('STARTING_FIELD_REFERENCE_SAVED',molecule,time.perf_counter()-start,flush=True)
    if molecule=='formamide':
        # Feed the existing common-target selector, with the old selected
        # products as a starting basis only; no old convergence is inherited.
        import shutil
        dest=root/'complete_kinetic_starting_gvpt2/K48';dest.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest/'complete_reference_shared.npz')
        seed=parent/'robust_closure/shared_targets_E5500/quadratic/mixed_refinement_solution.npz'
        if seed.exists():
            target=dest/'targets_seed';target.mkdir(exist_ok=True);shutil.copy2(seed,target/'mixed_refinement_solution.npz')
    else:
        # Existing periodic shared-target driver reads this identity and path.
        identity.update(mode_sha256=[sha(base/'periodic_complete_metric/mode_N95.npz')])
        save(out/'model_identity.json',identity)
        import shutil
        target=base/('shared_gradient_periodic_coupled_matched'if periodic_transverse else 'shared_gradient_coupled_matched');target.mkdir(exist_ok=True)
        shutil.copy2(path,target/'complete_reference.npz')
        save(target/'model_identity.json',identity)
    return path


def solve_shared_gradient_start(molecule):
    """Use the unchanged selected-CI continuation on the new acquired field."""
    prepare_shared_gradient_increment(molecule)
    parent=Path('docs/science')/(molecule+'_reduced_202611'+('22'if molecule=='formamide'else'23'))/'oracle'
    if molecule=='formamide':
        targets=[(0,)*10]+[(i,)+(0,)*9 for i in (1,2,3)]+[(0,)+tuple(int(i==j)for i in range(9))for j in range(9)]
        for quanta in (3,4):
            solve_shared_coupled_targets(parent/'harmonic_baseline',maximum_total_quanta=quanta,maximum_selected=8192,
                model_directory=(parent/'shared_gradient_local_LAM_start/coupled_matched').resolve(),target_states=targets,
                number_local_stretches=5,energy_ceiling_cm=5500.)
        return
    base=parent/'xh_local'
    for quanta in (3,4):
        solve_shared_coupled_targets(base,maximum_total_quanta=quanta,model_directory='shared_gradient_coupled_matched')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('shared-gradient-solve','shared-gradients','preflight','acquire','status','fit','contract','gvpt2','operators','catalogue','periodic','coupled','shared2','shared3','shared4'))
    parser.add_argument('--molecule',choices=('methanol','formamide'),default='methanol')
    args = parser.parse_args()
    if args.stage == 'shared-gradient-solve':solve_shared_gradient_start(args.molecule);raise SystemExit
    if args.stage == 'shared-gradients':acquire_shared_gradient_start(args.molecule);raise SystemExit
    if args.stage == 'preflight':
        *_, result = reference(); print(json.dumps(result, indent=2))
    elif args.stage == 'acquire': acquire()
    elif args.stage == 'fit': fit()
    elif args.stage == 'contract': contract()
    elif args.stage == 'gvpt2': gvpt2()
    elif args.stage == 'operators': prepare_common_operators(ROOT,DEFINITION,ROOT/'gvpt2_standard/state.fchk')
    elif args.stage == 'periodic':qualify_periodic_reference()
    elif args.stage == 'coupled':prepare_coupled_model(ROOT,lam_indices=(len(json.loads((ROOT/'reference_identity.json').read_text())['local_bonds']),),mode_paths=(ROOT/'periodic_complete_metric/mode_N95.npz',),output_name='periodic_coupled',complete_kinetic=True)
    elif args.stage in ('shared2','shared3','shared4'):solve_shared_coupled_targets(ROOT,maximum_total_quanta=int(args.stage[-1]),model_directory='periodic_coupled')
    elif args.stage == 'catalogue': catalogue_essential_couplings(ROOT,DEFINITION)
    else: status()
