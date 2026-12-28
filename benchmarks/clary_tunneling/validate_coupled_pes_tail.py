"""Independent two-mode published-PES test of the spectral occupation tail.

Runs only on Oracle. All dense values evaluate the original published analytic
PES, not the acquired quartic field. Spectators and the IRC coordinate are fixed.
The reference uses a constant-mass modal basis on a fixed physical plane.
The same plane is expressed locally in nonredundant native internal coordinates
for HDCPT2, including its transformed metric. No claim of a complete
molecular variational spectrum or channel-dependent kinetic replacement is made.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import socket
import sys
import time


def save(path, value):
    import numpy as np
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, default=convert, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def setup(args):
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required; no laptop numerical execution')
    sys.path.insert(0, str(args.source_job))
    from refit_stationary_zaff_hierarchy import configure
    configure(args.source_job, args.source_job/'inputs', args.source_job/'kinetic_code')
    import matrix_trinity, matrix_dvr
    for module in (matrix_trinity, matrix_dvr):
        module.__path__.insert(0, str(args.job/'owner'/module.__name__))
    args.job.mkdir(exist_ok=True, parents=True)


def source(args, *, internal=False, potential=True):
    import numpy as np
    from refit_stationary_zaff_hierarchy import stationary_inputs
    from validate_stationary_zaff_hierarchy import source_pes
    p, definition, atoms, mass, _ = stationary_inputs(args.source_job/'inputs', 'H_NH3', 'TS')
    raw = dict(np.load(p))
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.reaction_path import bond_change_analysis_definition
    from matrix_smith.definition_io import _symmetry_operations
    from matrix_core import read_sectioned_lines
    from matrix_smith.native_displacement import NativeInternalDisplacement
    native = bond_change_analysis_definition(read_gic_definition_from_xyzin(definition),
        atom_symbols=atoms, symmetry_operations=_symmetry_operations(read_sectioned_lines(definition)))
    kernel=NativeInternalDisplacement(native,raw['xyz'])
    pes, sha = (source_pes(args.source_job, args.source_job/'inputs', 'H_NH3')
                if potential else (None,None))
    w = raw['frequencies_cm']; pair = np.argsort(np.where(w > 0, w, np.inf))[:2]
    B = 0.529177210903
    kinetic_scale = 5140.487143715055**2/219474.6313632*B**2
    displacement=raw['vectors']/np.repeat(np.sqrt(mass),3)[:,None]*np.sqrt(kinetic_scale/abs(w))[None,:]
    _,jac,_=kernel.value(raw['xyz'])
    inverse_transform=np.linalg.inv(jac.T@displacement)
    selected=displacement[:,pair]
    def internal_map(x):
        xyz=raw['xyz']+(selected@x).reshape(raw['xyz'].shape)
        values,first,_=kernel.value(xyz)
        u=(inverse_transform@values)[pair]
        derivative=(inverse_transform@first.T@selected)[pair]
        return u,derivative,xyz
    origin = pes(raw['xyz']) if potential else 0.
    def evaluate(q):
        if pes is None:raise RuntimeError('PES access disabled for geometry-only adapter')
        x=np.asarray(q,float).copy()
        if internal:
            for _ in range(24):
                u,jac,xyz=internal_map(x)
                if max(abs(u-q))<1e-13:break
                x-=np.linalg.solve(jac,u-q)
            else:raise ValueError('local two-mode internal inverse failed')
            metric=jac@np.diag(w[pair])@jac.T
        else:
            xyz=raw['xyz']+(selected@x).reshape(raw['xyz'].shape)
            metric=np.diag(w[pair])
        potential = (pes(xyz)-origin)*219474.6313632
        return potential, metric
    evaluate.native_map=internal_map
    return evaluate, w[pair], dict(pair_indices=pair, frequencies_cm=w[pair],
        source_field_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        definition_sha256=hashlib.sha256(definition.read_bytes()).hexdigest(),
        PES_sha256=sha, PES_DOI='10.1021/jp1001513')


def plan(args):
    evaluate, w, identity = source(args)
    probes=[]
    for radius in (5., 6.):
        for q in itertools.product((-radius, 0., radius), repeat=2):
            v, g = evaluate(q)
            probes.append(dict(q=q, potential_cm=v, metric_eigenvalues_cm=__import__('numpy').linalg.eigvalsh(g)))
    save(args.job/'plan.json', dict(host=socket.getfqdn(), identity=identity,
        protocol_id='dvr-sparse-analytic-fit.v1',
        new_electronic_points=0, new_IRC_points=0, fitted_analytic_PES_only=True,
        selection='two lowest positive TS modes, determined before any spectrum comparison',
        controls=[dict(half_width=r, basis_per_axis=n, quadrature_per_axis=2*n+8)
                  for r,n in ((5.,32),(5.,40),(6.,40),(6.,48))],
        eigenvalues_per_control=120, energy_comparison_ceiling_cm=5000.,
        temperatures_K=[200.,250.,300.,400.,500.,600.,800.,1000.],
        numerical_level_tolerance_cm=1., partition_convergence_tolerance_fraction=.005,
        local_derivative_steps=[.04,.03], fixed_probes=probes,
        regularization_radii=[2.5,3.,4.], occupation_shell=2,
        kinetic_convention='exact constant-mass reference; locally transformed internal metric in HDCPT2; scalar constant cancels excitation energies',
        scope='conditional fixed two-mode physical plane at TS; other Cartesian modal amplitudes and IRC frozen; no molecular-rate certification',
        kinetic_sensitivity='partition-ratio sensitivity with a common transmission, not replacement of channel-resolved rates'))
    print('PLAN', identity, flush=True)


def local_model(args, *, internal=True):
    import numpy as np
    from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
    from matrix_trinity.hdc_polynomial import sam_hdc_polynomial_energy
    evaluate, w, _ = source(args, internal=internal)
    fields=[]
    for h in (.04,.03):
        axis=np.arange(-2,3)*h
        values=np.empty((5,5)); metrics=np.empty((5,5,2,2))
        for i,j in itertools.product(range(5),repeat=2):
            values[i,j],metrics[i,j]=evaluate([axis[i],axis[j]])
        weights=[]
        for order in range(5):
            rhs=np.zeros(5);rhs[order]=__import__('math').factorial(order)
            weights.append(np.linalg.solve(np.array([axis**n for n in range(5)]),rhs))
        def derivative(a, counts):
            return np.einsum('i,j,ij...->...',weights[counts[0]],weights[counts[1]],a)
        tensors=[]
        for order in (3,4):
            tensor=np.empty((2,)*order)
            for indices in itertools.product(range(2),repeat=order):
                tensor[indices]=derivative(values,[indices.count(0),indices.count(1)])
            tensors.append(tensor)
        g1=np.stack([derivative(metrics,[int(i==0),int(i==1)]) for i in range(2)],axis=-1)
        g2=np.empty((2,)*4)
        for i,j in itertools.product(range(2),repeat=2):
            g2[:,:,i,j]=derivative(metrics,[int(i==0)+int(j==0),int(i==1)+int(j==1)])
        field=SAMVPT2Field(w,*tensors,g1,g2,0.,'complete','conditional-native-TS-pair')
        model=sam_hdc_polynomial_energy(field)
        fields.append((field,model))
    field,model=fields[-1]
    save(args.job/('local_field.json' if internal else 'cartesian_local_field.json'),dict(frequencies_cm=w,fundamentals_cm=model.fundamentals_cm,
        x_matrix_cm=model.x_matrix_cm,cubic_cm=field.cubic_cm,quartic_cm=field.quartic_cm,
        metric_first_cm=field.metric_first_cm,metric_second_cm=field.metric_second_cm,
        fundamental_step_difference_cm=model.fundamentals_cm-fields[0][1].fundamentals_cm,
        x_step_difference_cm=model.x_matrix_cm-fields[0][1].x_matrix_cm))
    return field, model


def product_operator(B,D,V,G):
    """Flat-measure tensor sine weak form, with no coefficient pruning."""
    from scipy.sparse.linalg import LinearOperator
    n=B.shape[1]
    def action(vector):
        C=vector.reshape(n,n)
        psi=B@C@B.T;d0=D@C@B.T;d1=B@C@D.T
        return (B.T@(V*psi)@B + .5*(D.T@(G[:,:,0,0]*d0+G[:,:,0,1]*d1)@B
            + B.T@(G[:,:,1,0]*d0+G[:,:,1,1]*d1)@D)).ravel()
    return LinearOperator((n*n,n*n),matvec=action,dtype=float)


def checks(args):
    import numpy as np
    from scipy.sparse.linalg import eigsh
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    from matrix_trinity.curvilinear_vpt2 import _solve_modal_vpt2
    rules=sine_product_quadrature([[-7.,7.]],[36],[80])
    axis=rules['points'][:,0];B=rules['values'];D=-rules['momenta'][:,0,:].imag
    q0,q1=np.meshgrid(axis,axis,indexing='ij')
    G=np.broadcast_to(np.diag([500.,700.]),q0.shape+(2,2))
    K=np.array([[500.,60.],[60.,700.]])
    V=.5*(500*q0*q0+700*q1*q1+120*q0*q1)
    H=product_operator(B,D,V,G)
    ev=np.sort(eigsh(H,k=12,which='SA',tol=1e-10,return_eigenvectors=False))
    half=np.diag(np.sqrt([500.,700.]))
    frequencies=np.sqrt(np.linalg.eigvalsh(half@K@half))
    exact=np.sort([(i+.5)*frequencies[0]+(j+.5)*frequencies[1]
                   for i,j in itertools.product(range(8),repeat=2)])[:12]
    error=max(abs(ev-exact))
    if error>1e-5:raise ValueError('coupled harmonic variational operator check failed')
    fi,mi=local_model(args);fc,mc=local_model(args,internal=False)
    pts=[]
    for f in (fi,fc):
        pts.append(_solve_modal_vpt2(f.frequencies_cm,np.eye(2),f.cubic_cm,f.quartic_cm,
            f.metric_first_cm,f.metric_second_cm,0.,denominator_tolerance_cm=1e-6,
            coefficient_tolerance_cm=0.))
    difference=pts[0].fundamentals_cm-pts[1].fundamentals_cm
    save(args.job/'checks.json',dict(coupled_harmonic_operator_maximum_error_cm=error,
        native_cartesian_VPT2_fundamental_difference_cm=difference,
        native_cartesian_HDC_fundamental_difference_cm=mi.fundamentals_cm-mc.fundamentals_cm,
        coordinate_control='same physical plane, transformed potential and metric; absolute scalar shift excluded',
        passed=bool(error<1e-5 and max(abs(difference))<.1)))
    if max(abs(difference))>=.1:raise ValueError('native/Cartesian VPT2 excitation control failed')
    print('CHECKS',error,difference,flush=True)


def solve(args):
    import numpy as np
    from scipy.sparse.linalg import eigsh
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    evaluate, w, _ = source(args)
    plan_data=json.loads((args.job/'plan.json').read_text())
    for control in plan_data['controls']:
        r=control['half_width'];n=control['basis_per_axis'];nq=control['quadrature_per_axis']
        tag=f'R{r:g}_N{n}';path=args.job/(tag+'.npz')
        if path.exists():
            print('RESUMED',tag,flush=True);continue
        started=time.monotonic()
        rule=sine_product_quadrature([[-r,r]],[n],[nq])
        axis=rule['points'][:,0];B=rule['values'];D=rule['momenta'][:,0,:].imag*-1
        sample=args.job/(tag+'_potential.npz')
        if sample.exists():
            data=np.load(sample);V=data['potential'];G=data['metric']
        else:
            V=np.empty((nq,nq));G=np.empty((nq,nq,2,2))
            for i,j in itertools.product(range(nq),repeat=2):
                V[i,j],G[i,j]=evaluate([axis[i],axis[j]])
                if j==nq-1 and i%8==0:print('PES',tag,i+1,'/',nq,flush=True)
            np.savez_compressed(sample,potential=V,metric=G,axis=axis)
        if np.linalg.eigvalsh(G).min()<=0:raise ValueError('nonpositive native metric')
        H=product_operator(B,D,V,G)
        # Fixed deterministic start; eigenvectors are retained for boundary checks.
        values,vectors=eigsh(H,k=120,which='SA',tol=1e-9,maxiter=12000,
                            ncv=min(n*n,260),v0=np.ones(n*n))
        order=np.argsort(values);values=values[order];vectors=vectors[:,order]
        residual=max(np.linalg.norm(H@vectors[:,i]-values[i]*vectors[:,i]) for i in range(120))
        boundary=[]
        mask=(abs(axis[:,None])>r-.5)|(abs(axis[None,:])>r-.5)
        for i in range(120):
            wave=B@vectors[:,i].reshape(n,n)@B.T
            boundary.append(float((wave[mask]**2).sum()))
        np.savez_compressed(path,levels_cm=values,excitation_cm=values-values[0],boundary_probability=boundary)
        save(path.with_suffix('.json'),dict(control=control,residual_cm=residual,
            minimum_metric_eigenvalue_cm=np.linalg.eigvalsh(G).min(),
            minimum_sampled_potential_cm=V.min(),elapsed_seconds=time.monotonic()-started))
        print('SOLVED',tag,'ground',values[0],'120th',values[-1], 'seconds',time.monotonic()-started,flush=True)


def report(args):
    import numpy as np
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh
    from scipy.optimize import linear_sum_assignment
    from scipy.special import eval_hermite, factorial
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    from matrix_dvr.regularized_modes import regularized_mode_levels,completed_diagonal_metric
    from matrix_trinity.spectral_tail import matched_diagonal_quartic,anchor_mode_spectra,spectral_matched_energies
    from matrix_trinity.statistical_partition import matched_occupation_partition
    field,model=local_model(args)
    plan_data=json.loads((args.job/'plan.json').read_text())
    T=np.asarray(plan_data['temperatures_K']);beta=1.4387768775039338/T
    spectra=[np.load(args.job/f"R{c['half_width']:g}_N{c['basis_per_axis']}.npz")['excitation_cm']
             for c in plan_data['controls']]
    reference=spectra[-1];qref=np.exp(-beta[:,None]*reference).sum(axis=1)
    use=reference<=plan_data['energy_comparison_ceiling_cm']
    controls=[dict(maximum_level_difference_below_ceiling_cm=max(abs(a[use]-reference[use])),
        partition_relative_difference=np.exp(-beta[:,None]*a).sum(axis=1)/qref-1) for a in spectra[:-1]]
    matched=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=2)
    low_occupations=np.asarray([(i,j) for i,j in itertools.product(range(3),repeat=2) if i+j<=2],int)
    qlow_model=np.exp(-beta[:,None]*(model.energies(low_occupations)-model.zero_point_cm)).sum(axis=1)
    qlow_reference=np.exp(-beta[:,None]*reference[:6]).sum(axis=1)
    qconstant=np.exp(np.asarray(matched['log_partition'])+beta*model.zero_point_cm)
    qconstant_control=qlow_reference+qconstant-qlow_model
    # Direct molecular diagonal cuts diagnose the physical intermode effect,
    # independently of both the QFF and the occupation completion.
    evaluator,_,_=source(args)
    cut_spectra=[]
    for i in range(2):
        checked=[]
        for count in (80,100):
            rule=sine_product_quadrature([[-6.,6.]],[count],[240])
            axis=rule['points'][:,0];B=rule['values'];D=-rule['momenta'][:,0,:].imag
            V=[]
            for x in axis:
                q=np.zeros(2);q[i]=x;V.append(evaluator(q)[0])
            H=.5*field.frequencies_cm[i]*(D.T@D)+B.T@(np.asarray(V)[:,None]*B)
            ev=eigh(H,eigvals_only=True);checked.append(ev[:65]-ev[0])
        cut_spectra.append(checked[-1])
        if max(abs(checked[-1][:30]-checked[0][:30]))>.1:
            raise ValueError('direct diagonal PES spectrum is not converged')
    qcuts=np.prod([np.exp(-beta[:,None]*ev).sum(axis=1) for ev in cut_spectra],axis=0)
    # A separate reference-anchored control removes errors inherited from
    # perturbative low energies. Only the six low roots enter its anchors;
    # all higher reference roots remain independent validation data.
    control=plan_data['controls'][-1];r=control['half_width'];n=control['basis_per_axis']
    rule=sine_product_quadrature([[-r,r]],[n],[control['quadrature_per_axis']])
    B=rule['values'];D=-rule['momenta'][:,0,:].imag;axis=rule['points'][:,0]
    data=np.load(args.job/f"R{r:g}_N{n}_potential.npz")
    _,vectors=eigsh(product_operator(B,D,data['potential'],data['metric']),k=6,which='SA',tol=1e-11)
    labels=np.asarray([(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)])
    ho=np.asarray([eval_hermite(k,axis)*np.exp(-axis**2/2)*np.pi**(-.25)/np.sqrt(2**k*factorial(k))
                   *np.sqrt(rule['weights']) for k in range(3)])
    projections=B.T@ho.T
    overlap=np.asarray([np.outer(projections[:,i],projections[:,j]).ravel()@vectors for i,j in labels])**2
    row_ids,assigned=linear_sum_assignment(-overlap)
    if not np.array_equal(row_ids,np.arange(6)) or assigned[0]!=0:
        raise ValueError('independent low-state assignment failed')
    low=reference[assigned]
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    nu=low[1:3];x=np.array([[(low[3]-2*nu[0])/2,low[4]-nu.sum()],
                           [low[4]-nu.sum(),(low[5]-2*nu[1])/2]])
    anchored_model=HDCPolynomialEnergy(0.,nu,x)
    anchored_partition=matched_occupation_partition(anchored_model,inverse_temperatures=beta,max_total_quanta=2)
    reference_anchored=[]
    idx=np.arange(2)
    c=field.cubic_cm[idx,idx,idx];d=field.quartic_cm[idx,idx,idx,idx]
    g1=field.metric_first_cm[idx,idx,idx];g2=field.metric_second_cm[idx,idx,idx,idx]
    match=matched_diagonal_quartic(field.frequencies_cm,c,d,g1,g2,np.diag(model.x_matrix_cm))
    occupations=np.asarray(list(itertools.product(range(65),repeat=2)),int)
    rows=[]
    for radius in plan_data['regularization_radii']:
        try:
            for i in range(2):
                completed_diagonal_metric(np.array([0.]),field.frequencies_cm[i],g1[i],g2[i],
                    damping_radius=radius)
        except ValueError as exc:
            rows.append(dict(radius=radius,admissible=False,reason=str(exc)))
            continue
        raw=[]
        for i in range(2):
            quartic=match['effective_quartic_cm'][i];cubic=c[i];w=field.frequencies_cm[i]
            margin=w-3*cubic*cubic/(8*quartic) if quartic>0 else -1.
            levels=regularized_mode_levels(float(w),float(cubic),float(quartic),max_quanta=64,
                grid_points=400,half_width=18.,model='quartic-single-well' if margin>0 else 'protected-gaussian',
                damping_radius=radius,wall_height_cm=0.,metric_first_cm=float(g1[i]),
                metric_second_cm=float(g2[i]),metric_damping_radius=radius)
            raw.append(levels['excitation_levels_cm'])
        levels=anchor_mode_spectra(np.asarray(raw),model.fundamentals_cm,np.diag(model.x_matrix_cm))['levels_cm']
        pair=(0,1) if model.x_matrix_cm[0,1]>=0 else None
        energy=spectral_matched_energies(model,occupations,matched,levels,coupled_pair=pair)-model.zero_point_cm
        energy=np.sort(energy)
        q=np.exp(-beta[:,None]*energy).sum(axis=1)
        # The first six roots span the two-quanta pair manifold. Give both
        # models exactly the same reference low roots to isolate the tail.
        qlow=np.exp(-beta[:,None]*reference[:6]).sum(axis=1)
        qcontrolled=qlow+np.exp(-beta[:,None]*energy[6:]).sum(axis=1)
        rows.append(dict(radius=radius,admissible=True,coupled_pair=pair,partition=q,
            partition_relative_error=q/qref-1,low_roots_matched_partition=qcontrolled,
            tail_only_relative_error=qcontrolled/qref-1,
            reference_tail_fraction=1-qlow/qref,
            error_relative_to_reference_tail=(qcontrolled-qref)/(qref-qlow),
            first_30_level_errors_cm=energy[:30]-reference[:30],
            ground_and_ZPE='each spectrum normalized at its own ground; absolute molecular ZPE not tested',
            rate_sensitivity_with_common_transmission=qcontrolled/qref-1))
        truth_match=matched_diagonal_quartic(field.frequencies_cm,c,d,g1,g2,np.diag(x))
        truth_raw=[]
        for i in range(2):
            quartic=truth_match['effective_quartic_cm'][i];w=field.frequencies_cm[i]
            margin=w-3*c[i]*c[i]/(8*quartic) if quartic>0 else -1.
            value=regularized_mode_levels(float(w),float(c[i]),float(quartic),max_quanta=64,
                grid_points=400,half_width=18.,model='quartic-single-well' if margin>0 else 'protected-gaussian',
                damping_radius=radius,wall_height_cm=0.,metric_first_cm=float(g1[i]),
                metric_second_cm=float(g2[i]),metric_damping_radius=radius)
            truth_raw.append(value['excitation_levels_cm'])
        truth_levels=anchor_mode_spectra(np.asarray(truth_raw),nu,np.diag(x))['levels_cm']
        truth_energy=spectral_matched_energies(anchored_model,occupations,anchored_partition,
            truth_levels,coupled_pair=(0,1) if x[0,1]>=0 else None)
        truth_q=np.exp(-beta[:,None]*truth_energy).sum(axis=1)
        reference_anchored.append(dict(radius=radius,partition_relative_error=truth_q/qref-1,
            error_relative_to_reference_tail=(truth_q-qref)/(qref-qlow_reference),
            references_used_for_matching=6,higher_reference_levels_used_for_matching=0))
    result=dict(identity=plan_data['identity'],temperatures_K=T,reference_partition=qref,
        reference_excitation_levels_cm=reference,numerical_controls=controls,
        extra_reference_levels_80_to_120_partition_fraction=np.exp(-beta[:,None]*reference[80:]).sum(axis=1)/qref,
        spectral_models=rows,common_scalar_potential_cm=0.,
        constant_gap_control=dict(partition=qconstant,partition_relative_error=qconstant/qref-1,
            low_roots_matched_partition=qconstant_control,
            low_roots_matched_relative_error=qconstant_control/qref-1),
        direct_diagonal_PES_excitation_levels_cm=cut_spectra,
        direct_diagonal_PES_product_relative_error=qcuts/qref-1,
        reference_anchored_controls=reference_anchored,
        constant_gap_with_reference_anchors_relative_error=np.exp(anchored_partition['log_partition'])/qref-1,
        reference_low_root_assignment=dict(labels=labels,root_indices=assigned,
            squared_overlaps=overlap[np.arange(6),assigned],fundamentals_cm=nu,x_matrix_cm=x),
        interpretation_of_low_root_control='The first six contributions are replaced by reference roots, while the high spectrum retains its acquired HDC anchors; residual errors include inherited anchor errors.',
        no_new_electronic_points=True,full_molecular_rates_replaced=False,
        interpretation='Independent original-PES spectrum on a fixed physical plane; native internal HDCPT2 includes the transformed metric. Conditional tail test, not full-dimensional molecular certification.',
        limitations=['Spectators and reactive coordinate frozen','Absolute ZPE not tested; constant scalar shift cancels from excitation energies',
                     'Rate sensitivity assumes identical transmission for this pair','Finite boxes; no global dissociation spectrum certified'])
    result['checks']=json.loads((args.job/'checks.json').read_text())
    result['source_sha256']={str(p.resolve().relative_to(args.job.resolve())):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__),*sorted((args.job/'owner').glob('*/*.py'))]}
    result['numerical_converged']=bool(max(abs(controls[-1]['partition_relative_difference']))<.005
        and controls[-1]['maximum_level_difference_below_ceiling_cm']<1.
        and max(abs(controls[-2]['partition_relative_difference']))<.005
        and controls[-2]['maximum_level_difference_below_ceiling_cm']<1.)
    save(args.job/'results.json',result)
    import csv
    selected=next(r for r in rows if r['radius']==3. and r['admissible'])
    anchored=next(r for r in reference_anchored if r['radius']==3.)
    with (args.job/'comparison.csv').open('w') as output:
        writer=csv.writer(output)
        writer.writerow(['T_K','reference_pair_Q','reference_tail_fraction','HDC_anchored_total_error_percent',
            'low_contributions_replaced_error_percent','reference_anchors_spectral_error_percent',
            'reference_anchors_constant_gap_error_percent'])
        for j,t in enumerate(T):
            writer.writerow([t,qref[j],selected['reference_tail_fraction'][j],
                100*selected['partition_relative_error'][j],100*selected['tail_only_relative_error'][j],
                100*anchored['partition_relative_error'][j],
                100*result['constant_gap_with_reference_anchors_relative_error'][j]])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained')
    ranks=np.arange(1,21)
    axes[0].plot(ranks,reference[1:21]/1000,'o-',ms=3,label='Original PES, coupled DVR')
    axes[0].plot(ranks,(reference[1:21]+np.asarray(selected['first_30_level_errors_cm'])[1:21])/1000,
        's--',ms=3,label='HDCPT2 anchors + continuation')
    axes[0].set(xlabel='Excited-state index',ylabel='Excitation / $10^3$ cm$^{-1}$',title='(a) Acquired low-energy model')
    axes[0].legend(fontsize=7,frameon=False)
    errors=np.array([r['partition_relative_error'] for r in reference_anchored])*100
    axes[1].fill_between(T,errors.min(axis=0),errors.max(axis=0),color='#007f86',alpha=.18,label='Spectral: radius 2.5–3')
    axes[1].plot(T,100*np.array(anchored['partition_relative_error']),'o-',ms=3,color='#007f86',label='Spectral: radius 3')
    axes[1].plot(T,100*np.array(result['constant_gap_with_reference_anchors_relative_error']),'s--',ms=3,color='#b76331',label='Constant boundary gaps')
    axes[1].axhline(0,color='.5',lw=.7)
    axes[1].set(xlabel='Temperature / K',ylabel='Partition and common-flux error / %',title='(b) Same six reference anchors')
    axes[1].legend(fontsize=7,frameon=False)
    fig.savefig(args.job/'comparison.pdf');fig.savefig(args.job/'comparison.png',dpi=190);plt.close(fig)
    print('RESULT numerical_converged',result['numerical_converged'],flush=True)
    for row in rows:print('TAIL',row['radius'],row.get('tail_only_relative_error',row.get('reason')),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--source-job',type=Path,required=True)
    parser.add_argument('stage',choices=['plan','solve','report','checks'])
    args=parser.parse_args();setup(args)
    globals()[args.stage](args)
