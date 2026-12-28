"""Fixed-action block resummation and full H+NH3 rates, acquired fields only."""
from pathlib import Path
import argparse,itertools,json,pickle,socket
from validate_coupled_pes_tail import setup,source,product_operator,save

LABELS=((0,0),(1,0),(0,1),(2,0),(1,1),(0,2))


def prepare(args):
    import numpy as np
    from scipy.sparse.linalg import eigsh
    from scipy.optimize import linear_sum_assignment
    from scipy.special import eval_hermite,factorial
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    from matrix_architect.native_coordinate_quartic import stationary_composition
    from refit_stationary_zaff_hierarchy import stationary_inputs,stationary_geometry
    from produce_complete_h2co_constants import production_model
    from matrix_trinity.fixed_action_spectral import perturbative_action_anchors
    geometry,w,identity=source(args,potential=False)
    p,definition,atoms,mass,_=stationary_inputs(args.source_job/'inputs','H_NH3','TS')
    raw=dict(np.load(p));realization,kernel=stationary_geometry(raw,definition,atoms,mass,args.job,transition_state=True)
    nf=pickle.loads((p.parent/'normal_form.pickle').read_bytes())
    stable=np.flatnonzero(nf.field.signed_frequencies_cm>0);selected=np.argsort(nf.field.signed_frequencies_cm[stable])[:2]
    slopes=(production_model(nf,1.).fundamentals_cm-production_model(nf,-1.).fundamentals_cm)[selected]/2
    # Jet of the SAME acquired full-native potential on the physical modal plane.
    scale=5140.487143715055**2/219474.6313632*.529177210903**2
    displacement=raw['vectors']/np.repeat(np.sqrt(mass),3)[:,None]*np.sqrt(scale/abs(raw['frequencies_cm']))[None,:]
    directions=displacement[:,stable[selected]]
    def jet(x):
        xyz=raw['xyz']+(directions@x).reshape(raw['xyz'].shape)
        u,j,h=kernel.value(xyz)
        return j.T@directions,np.einsum('ia,ijt,jb->tab',directions,h,directions)
    first,second=jet(np.zeros(2));thirds=[]
    for step in (.02,.01):
        third=np.stack([(jet(d)[1]-jet(-d)[1])/(2*step) for d in np.eye(2)*step],axis=-1)
        third=sum(third.transpose((0,)+tuple(k+1 for k in perm)) for perm in itertools.permutations(range(3)))/6
        thirds.append(third)
    third=(4*thirds[1]-thirds[0])/3
    archived=np.load(args.anchors/'full_native_field.npz');p2,p3,p4=[archived[k] for k in ('quadratic','cubic','quartic')]
    h,f3,f4=stationary_composition(p2,p3,p4,first,second,third)
    error=np.max(abs(h-np.diag(w)))
    if error>.1:raise ValueError('physical-plane quadratic jet mismatch: '+str(error))
    labels=np.asarray(LABELS)
    pt=perturbative_action_anchors(w,f3,f4,slopes,labels)
    controls={}
    for radius,n in ((5.,40),(6.,40),(6.,48)):
        rule=sine_product_quadrature([[-radius,radius]],[n],[2*n+8])
        axis=rule['points'][:,0];B=rule['values'];D=-rule['momenta'][:,0,:].imag
        xy=np.stack(np.meshgrid(axis,axis,indexing='ij'),axis=-1)
        u=np.load(args.anchors/f'native_geometry_R{radius:g}_N{n}.npz')['full_coordinates']
        V=np.einsum('ij,...i,...j->...',p2,u,u)/2+np.einsum('ijk,...i,...j,...k->...',p3,u,u,u)/6
        V+=np.einsum('ijkl,...i,...j,...k,...l->...',p4,u,u,u,u)/24
        potential_D=.5*np.einsum('...i,i,...i->...',xy,slopes,xy)
        ho=np.array([eval_hermite(k,axis)*np.exp(-axis**2/2)*np.pi**(-.25)/np.sqrt(2**k*factorial(k))*np.sqrt(rule['weights']) for k in range(3)])
        proj=B.T@ho.T
        energies=[];vectors0=None;assignment=None;confidence=None
        for action in (0.,-.02,-.01,.01,.02):
            path=args.job/f'block_R{radius:g}_N{n}_I{action:+.2f}.npz'
            if path.exists():
                cached=np.load(path);ev=cached['energies'];vectors=cached['vectors']
            else:
                G=np.broadcast_to(np.diag(w+action*slopes),V.shape+(2,2))
                H=product_operator(B,D,V+action*potential_D,G)
                ev,vectors=eigsh(H,k=6,which='SA',tol=1e-11,v0=np.ones(n*n))
                order=np.argsort(ev);ev=ev[order];vectors=vectors[:,order]
                np.savez_compressed(path,energies=ev,vectors=vectors)
            if action==0:
                overlap=np.array([np.outer(proj[:,i],proj[:,j]).ravel()@vectors for i,j in labels])**2
                rows,cols=linear_sum_assignment(-overlap);assignment=np.empty(6,int);assignment[rows]=cols
                confidence=overlap[np.arange(6),assignment]
                if np.min(confidence)<=.5:raise ValueError('ambiguous occupation assignment')
                vectors0=vectors[:,assignment]
                current=ev[assignment]
            else:
                rows,cols=linear_sum_assignment(-abs(vectors0.T@vectors)**2)
                order=np.empty(6,int);order[rows]=cols
                if np.min(abs(np.einsum('ij,ij->j',vectors0,vectors[:,order]))**2)<.99:
                    raise ValueError('action continuation lost state identity')
                current=ev[order]
            energies.append(current)
            print('BLOCK',radius,n,action,current,flush=True)
        E,em2,em1,ep1,ep2=energies
        b1=(ep1-em1)/.02;b2=(ep2-em2)/.04
        c1=(ep1+em1-2*E)/(.0002);c2=(ep2+em2-2*E)/(.0008)
        coeff=np.array([E,(4*b1-b2)/3,(4*c1-c2)/3])
        controls[f'R{radius:g}_N{n}']=dict(coefficients_cm=coeff,assignment=assignment,
            confidence=confidence,action_step_B_difference_cm=max(abs(b1-b2)),
            action_step_C_difference_cm=max(abs(c1-c2)))
    ref=controls['R6_N48'];var=np.asarray(ref['coefficients_cm'])
    result=dict(host=socket.getfqdn(),identity=identity,selected_stable_modes=selected,labels=labels,
        action_operator='sum b_i (p_i^2+x_i^2)/2; reactive coordinate remains an action',
        action_slopes_cm=slopes,perturbative_coefficients_cm=pt,variational_coefficients_cm=var,
        block_frequencies_cm=w,block_cubic_cm=f3,block_quartic_cm=f4,
        physical_plane_hessian_maximum_error_cm=error,controls=controls,
        native_field_sha256=__import__('hashlib').sha256((args.anchors/'full_native_field.npz').read_bytes()).hexdigest(),
        new_PES_points=0,new_electronic_points=0,reference_spectrum_used_for_fit=False,
        baseline_weyl_correction_retained=True,
        interpretation='local higher-order block resummation, perturbatively subtracted; not a new full saddle normal-form transformation')
    save(args.job/'fixed_action_block.json',result)
    from matrix_trinity.fixed_action_spectral import FixedActionSpectralCorrection
    correction=FixedActionSpectralCorrection(labels,var,pt)
    for I in (-1.,0.,1.):
        model=correction.apply(production_model(nf,I),selected,I)
        print('FULLMODEL',I,model.zero_point_cm,model.fundamentals_cm,model.x_matrix_cm[:2,:2],flush=True)
    print('BLOCK_COEFFICIENT_DIFFERENCE',var-pt,flush=True)


def response(args):
    import numpy as np
    from scipy.sparse.linalg import eigsh
    from scipy.optimize import linear_sum_assignment
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    from matrix_trinity.fixed_action_spectral import perturbative_action_anchors
    data=json.loads((args.job/'fixed_action_block.json').read_text())
    w=np.array(data['block_frequencies_cm']);b=np.array(data['action_slopes_cm'])
    labels=np.asarray(data['labels']);f3=np.array(data['block_cubic_cm']);f4=np.array(data['block_quartic_cm'])
    rule=sine_product_quadrature([[-6.,6.]],[48],[104])
    axis=rule['points'][:,0];B=rule['values'];D=-rule['momenta'][:,0,:].imag
    xy=np.stack(np.meshgrid(axis,axis,indexing='ij'),axis=-1)
    u=np.load(args.anchors/'native_geometry_R6_N48.npz')['full_coordinates']
    field=np.load(args.anchors/'full_native_field.npz');p2,p3,p4=[field[k] for k in ('quadratic','cubic','quartic')]
    V=np.einsum('ij,...i,...j->...',p2,u,u)/2+np.einsum('ijk,...i,...j,...k->...',p3,u,u,u)/6
    V+=np.einsum('ijkl,...i,...j,...k,...l->...',p4,u,u,u,u)/24
    vD=.5*np.einsum('...i,i,...i->...',xy,b,xy)
    reference=np.load(args.job/'block_R6_N48_I+0.00.npz')['vectors'][:,data['controls']['R6_N48']['assignment']]
    difference=np.array(data['variational_coefficients_cm'])-np.array(data['perturbative_coefficients_cm'])
    rows=[]
    for action in (-1.,-.5,.5,1.):
        cache=args.job/f'response_I{action:+.2f}.npz'
        if cache.exists():
            c=np.load(cache);energies=c['energies'];vectors=c['vectors']
        else:
            H=product_operator(B,D,V+action*vD,np.broadcast_to(np.diag(w+action*b),V.shape+(2,2)))
            energies,vectors=eigsh(H,k=6,which='SA',tol=1e-11,v0=np.ones(48**2))
            np.savez_compressed(cache,energies=energies,vectors=vectors)
        overlap=abs(reference.T@vectors)**2;ri,ci=linear_sum_assignment(-overlap)
        assigned=np.empty(6,int);assigned[ri]=ci;confidence=overlap[np.arange(6),assigned]
        if min(confidence)<=.5:raise ValueError('response validation loses occupation identity')
        exact=energies[assigned]-perturbative_action_anchors(w+action*b,f3,f4,b,labels)[0]
        approximate=np.array([1.,action,action**2])@difference
        error=approximate-exact
        rows.append(dict(action=action,correction_taylor_error_cm=error,minimum_squared_overlap=min(confidence)))
    maximum=max(np.max(abs(r['correction_taylor_error_cm'])) for r in rows)
    save(args.job/'action_validation.json',dict(controls=rows,maximum_taylor_error_cm=maximum,
        action_domain=[-1.,1.],tolerance_cm=10.,passed=bool(maximum<10.),
        numerical_control_only=True,new_QM_points=0))
    if maximum>=10.:raise ValueError('action-response quadratic approximation exceeds 10 cm-1')
    print('ACTION_RESPONSE_VALIDATED',maximum,flush=True)


def rates(args):
    import numpy as np
    from matrix_trinity.fixed_action_spectral import FixedActionSpectralCorrection
    from matrix_trinity.mixed_statistical import occupation_shells
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from matrix_kinetics.rates import HC_OVER_KB_CM_K
    from produce_complete_h2co_constants import production_model
    import compute_reference_lam_rates as owner
    from freeze_reference_sctst_sct import compute_spectra,complete_statistics
    action_check=json.loads((args.job/'action_validation.json').read_text())
    if not action_check['passed']:raise ValueError('unqualified fixed-action response')
    measure=owner.frozen_measure
    def baseline_measure(model,states,shell,folder):
        # Keep archived weights immutable. New energy models receive their own
        # qualified occupation measure and resumable checkpoints.
        destination=args.job/'baseline_WL';destination.mkdir(exist_ok=True)
        return measure(model,states,shell,destination)
    owner.frozen_measure=baseline_measure
    d0=owner.input_data('H_NH3')
    block=json.loads((args.job/'fixed_action_block.json').read_text())
    correction=FixedActionSpectralCorrection(np.asarray(block['labels']),
        np.asarray(block['variational_coefficients_cm']),np.asarray(block['perturbative_coefficients_cm']))
    selected=block['selected_stable_modes'];nf=d0['nf'];audit=[];chosen=None
    def model(I):return correction.apply(production_model(nf,I),selected,I)
    for shell in range(5):
        states=np.array(list(occupation_shells(len(model(0).fundamentals_cm),shell)),int)
        low=model(-1).energies(states);A=model(0).energies(states);high=model(1).energies(states)
        B=(high-low)/2;C=(high+low)/2-A
        try:matched_occupation_partition(model(0),inverse_temperatures=HC_OVER_KB_CM_K/d0['T'],max_total_quanta=shell);positive=True
        except ValueError:positive=False
        good=bool(np.all(B>0) and np.all(C>0) and positive)
        audit.append(dict(shell=shell,states=len(states),nonpositive_slope=int(sum(B<=0)),
            nonpositive_curvature=int(sum(C<=0)),positive_statistical_domain=positive,admitted=good))
        if good and all(row['admitted'] for row in audit):chosen=(shell,states,A,B,C)
    if chosen is None:raise ValueError('corrected ground core inadmissible')
    shell,states,A,B,C=chosen
    path,values,source_summary=owner.source_path('H_NH3',states)
    folder=args.job/'corrected';folder.mkdir(exist_ok=True)
    weights,wl=measure(model(0),states,shell,folder)
    d=dict(d0,model=model(0),states=states,A=A,B=B,C=C,maximum=shell,weights=weights,WL=wl,
        path=path,values=values,source_summary=source_summary,keep=np.ones(len(states),bool),
        output_directory=folder,wagner=np.zeros((len(states),len(d0['energies']))))
    np.savez_compressed(folder/'normal_form_channels.npz',states=states,A=A,B=B,C=C,
        ground_correction_cm=block['variational_coefficients_cm'][0][0]-block['perturbative_coefficients_cm'][0][0])
    results={}
    for name,current in (('baseline',d0),('corrected',d)):
        dest=args.job/name;dest.mkdir(exist_ok=True);current=dict(current,output_directory=dest)
        target=dest/'rates.json'
        if target.exists():
            results[name]=json.loads(target.read_text());print('RESUMED_RATES',name,flush=True);continue
        E,table,diagnostics=compute_spectra(current)
        req=dest/'wagner_request.npz'
        np.savez(req,A=current['A'],B=current['B'],C=current['C'],E=E,
            left=current['values'][0],right=current['values'][-1],R0=current['R0'])
        np.save(dest/'wagner.npy',table[:,1]);np.save(dest/'wagner_done.npy',np.zeros(len(current['states']),bool))
        import subprocess,sys
        with (dest/'wagner.log').open('w') as log:
            worker=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--job',str(args.job),
                '--source-job',str(args.source_job),'--anchors',str(args.anchors),
                '--request',str(req),'wagner'],stdout=log,stderr=subprocess.STDOUT)
        if worker.returncode:raise ValueError('original Wagner worker failed; see '+str(dest/'wagner.log'))
        if not np.all(np.load(dest/'wagner_done.npy')):raise ValueError('original Wagner comparator incomplete')
        table[:,2]=np.load(dest/'wagner.npy')
        r=complete_statistics(current,E,table)
        r.update(names=owner.NAMES,temperatures_K=current['T'],units=current['units'],
            diagnostics=diagnostics,occupation_domain=audit if name=='corrected' else current['occupation_domain'],
            WL=current['WL'],reactant_WL_relative_standard_error=current['reactant_WL_RSE'],
            ground_origin_cm=current['model'].zero_point_cm,
            new_PES_points=0,new_QM_points=0,
            source_path_modified=False,reactant_partition_modified=False,
            statistical_model='complete positive low occupation shell and shared disjoint matched reservoirs',
            sectors='anharmonic SAM, reactant inversion DVR, quantum rotational convolution',
            absolute_molecular_accuracy_qualified=False)
        if name=='corrected':
            r['controls']={}
            for label,settings in (('energy5',dict(de=5.)),('spatial8',dict(subdivisions=8))):
                ec,tc,_=compute_spectra(current,only_hybrid=True,**settings)
                rc=complete_statistics(current,ec,tc,save_spectra=False)
                r['controls'][label]=dict(rates=rc['rates'][0],relative_change=rc['rates'][0]/r['rates'][3]-1)
        save(target,r);results[name]=r;print('MOLECULAR_RATES',name,r['rates'],flush=True)
    old=np.asarray(results['baseline']['rates']);new=np.asarray(results['corrected']['rates'])
    save(args.job/'molecular_comparison.json',dict(temperatures_K=d0['T'],names=owner.NAMES,
        baseline_rates=old,corrected_rates=new,relative_change=new/old-1,
        corrected_SCT_column_scope='same source path with corrected statistical completion; baseline SCT is the standalone comparator',
        fixed_action_block=block,new_PES_points=0,new_electronic_points=0))
    import csv
    with (args.job/'molecular_rates.csv').open('w') as output:
        writer=csv.writer(output,lineterminator='\n');writer.writerow(['T_K','SCT_baseline','SCTST_baseline','Wagner_baseline',
            'hybrid_baseline','SCTST_block','Wagner_block','hybrid_block'])
        for j,t in enumerate(d0['T']):writer.writerow([t,*old[:,j],*new[[1,2,3],j]])


def wagner(args):
    import hashlib,subprocess
    import wagner2013_reference as reference
    import compute_reference_lam_rates as owner
    reference.CACHE=args.job/'wagner';reference.SOURCE=reference.CACHE/'code/paprob1.f'
    if hashlib.sha256(reference.SOURCE.read_bytes()).hexdigest()!=reference.SHA256:
        raise ValueError('published Wagner source differs')
    library=reference.CACHE/'code/libpaprob1.dylib'
    if not library.exists():
        subprocess.run(['gfortran','-O2','-std=legacy','-fPIC','-shared',
            str(reference.SOURCE),'-o',str(library)],check=True,capture_output=True)
    owner.wagner_worker(args.request)


def report(args):
    import numpy as np
    import hashlib
    original=json.loads((args.job/'baseline/rates.json').read_text())
    corrected=json.loads((args.job/'corrected/rates.json').read_text())
    block=json.loads((args.job/'fixed_action_block.json').read_text())
    action=json.loads((args.job/'action_validation.json').read_text())
    T=np.array(original['temperatures_K']);baseline=np.array(original['rates']);new=np.array(corrected['rates'])
    # Published same-PES variational reference already used in the manuscript.
    rt=np.array([300.,500.,600.,1000.]);reference=np.array([3.57e-20,1.34e-16,1.23e-15,1.42e-13])
    ids=np.array([np.flatnonzero(T==t)[0] for t in rt])
    change=new[3]/baseline[3]-1
    control=max(max(abs(np.array(r['relative_change']))) for r in corrected['controls'].values())
    spectral=np.array(block['variational_coefficients_cm'])
    coefficient=max(np.max(abs(np.array(row['coefficients_cm'])-spectral)) for row in block['controls'].values())
    improved=bool(np.all(abs(new[3,ids]/reference-1)<abs(baseline[3,ids]/reference-1)))
    output=dict(host=socket.getfqdn(),numerical_checks_passed=bool(action['passed'] and control<.005 and coefficient<.1),
        molecular_improvement_demonstrated=improved,replaces_production_model=False,
        reference_DOI='10.1063/1.3605242',reference_kind='published same-PES variational rates; no empirical correction',
        reference_temperatures_K=rt,reference_rates=reference,
        baseline_reference_errors=baseline[3,ids]/reference-1,
        block_reference_errors=new[3,ids]/reference-1,
        relative_hybrid_rate_change=change,maximum_grid_rate_change=control,
        maximum_basis_box_action_coefficient_change_cm=coefficient,
        maximum_action_taylor_error_cm=action['maximum_taylor_error_cm'],
        ground_correction_cm=corrected['ground_origin_cm']-original['ground_origin_cm'],
        baseline_tail_fraction_1000=original['tail_fraction'][3][-1],
        block_tail_fraction_1000=corrected['tail_fraction'][3][-1],
        interpretation='An isolated-pair spectral improvement does not validate its block substitution in the molecular saddle model. The lower channel origin and lower full-bath excitations increase complete rates; spectator interactions and outer path are not resummed.',
        new_PES_points=0,new_electronic_points=0,
        source_sha256={str(p.resolve().relative_to(args.job.resolve())):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),args.job/'owner/matrix_trinity/fixed_action_spectral.py',
                args.job/'fixed_action_block.json',args.job/'action_validation.json',
                args.job/'baseline/rates.json',args.job/'corrected/rates.json']})
    save(args.job/'qualification.json',output)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.5),layout='constrained')
    axes[0].semilogy(T,baseline[3],'o-',color='#007f86',label='Full saddle field')
    axes[0].semilogy(T,new[3],'s-',color='#a8653d',label='Fixed-action block')
    axes[0].semilogy(rt,reference,'D',color='#303030',label='Published same-PES reference')
    axes[0].set(xlabel='Temperature / K',ylabel=r'$k$ / cm$^3$ molecule$^{-1}$ s$^{-1}$',title='(a) Complete SCTST + SCT rates')
    axes[0].legend(frameon=False,fontsize=7)
    axes[1].plot(rt,100*(baseline[3,ids]/reference-1),'o-',color='#007f86',label='Full saddle field')
    axes[1].plot(rt,100*(new[3,ids]/reference-1),'s-',color='#a8653d',label='Fixed-action block')
    axes[1].axhline(0,color='.5',lw=.7)
    axes[1].set(xlabel='Temperature / K',ylabel='Deviation from published reference / %',title='(b) Molecular accuracy')
    axes[1].legend(frameon=False,fontsize=7)
    fig.savefig(args.job/'fixed_action_rates.pdf');fig.savefig(args.job/'fixed_action_rates.png',dpi=180)
    plt.close(fig)
    print('QUALIFICATION',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--source-job',type=Path,required=True)
    parser.add_argument('--anchors',type=Path,required=True)
    parser.add_argument('--request',type=Path)
    parser.add_argument('stage',choices=['prepare','response','rates','wagner','report'])
    args=parser.parse_args();setup(args)
    __import__('sys').path.insert(0,str(args.source_job/'kinetic_code/benchmarks/clary_tunneling'))
    globals()[args.stage](args)
