"""Four angular DVR coordinates coupled to the two remaining odd oscillators.

Only the fifteen reflection-even bath coordinates are eliminated adiabatically.
The two odd coordinates retain their complete mixed kinetic blocks and are
quantized in a total-quanta harmonic basis. No new electronic source is used.
"""
from pathlib import Path
import hashlib,inspect,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.schur_bath import conditional_quadratic_bath,conditional_cartesian_frame
from matrix_trinity.coupled_bath_galerkin import contract_active_quadratic_bath
from matrix_rovib.vibin import modes_from_hessian
from odd_bath_fields import build_fields
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
OUT=ROOT/os.environ.get('IA_ODD_OUTPUT','cartesian_normal_bath/odd_bath_parent')


def state(stage,**kw):
    OUT.mkdir(parents=True,exist_ok=True);item=dict(stage=stage,new_QM=0,final_DeltaVib_ready=False,**kw)
    base.save(OUT/'status.json',item);print(json.dumps(item,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else str(a)),flush=True)


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote nuclear work only')
    nq=int(os.environ.get('IA_ODD_QUADRATURE','9'));nw=int(os.environ.get('IA_ODD_PERIODIC_QUADRATURE','17'))
    retained=int(os.environ.get('IA_ODD_ACTIVE_STATES','40'));cutoffs=tuple(int(v) for v in os.environ.get('IA_ODD_CUTOFFS','0,2,4,8,12').split(','))
    state_count=int(os.environ.get('IA_ODD_STATE_COUNT','6'))
    if state_count<1:raise ValueError('At least the nuclear ground state is required')
    degree=int(os.environ.get('IA_ODD_DEGREE','4'));fourier=int(os.environ.get('IA_ODD_FOURIER','3'))
    minimum_file=os.environ.get('IA_ODD_MINIMUM_SURFACE');minimum_surface=None
    if minimum_file:
        from matrix_dvr.periodic_hermite import periodic_surface_from_dict
        minimum_surface=periodic_surface_from_dict(json.loads((ROOT/minimum_file).read_text()))
    embedding=os.environ.get('IA_ODD_EMBEDDING','linear_cartesian')
    bath_order=None
    if embedding=='physical_tree':bath_order=json.loads((ROOT/'physical_mean_bath/coordinates.json').read_text())['bath_order']
    elif embedding!='linear_cartesian':raise ValueError('Known nuclear embedding required')
    kind=os.environ.get('IA_ODD_QUADRATURE_KIND','gaussian')
    if kind not in ('gaussian','profiled'):raise ValueError('Known angular integration rule required')
    suffix=os.environ.get('IA_ODD_RUN_SUFFIX','')
    representation=os.environ.get('IA_ODD_BASIS_REPRESENTATION','complex')
    if representation not in ('complex','real'):raise ValueError('Known Fourier representation required')
    if representation=='real' and kind=='profiled':raise ValueError('Real Fourier representation requires Gaussian quadrature')
    if representation=='real':suffix+='_real'
    if any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in suffix):raise ValueError('Simple run suffix required')
    folder=OUT/f'P{degree}_q{nq}_k{fourier}_w{nw}_M{retained}{suffix}{"_profiled" if kind=="profiled" else ""}';folder.mkdir(parents=True,exist_ok=True)
    angular=ROOT/'global_angular_chart';modelpath=ROOT/os.environ.get('IA_ODD_MODEL','cartesian_normal_bath/predictive_hermite/model.json')
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((angular/'retained_bath_continued_margin0p1.json').read_text()))
    model=base.PeriodicQuadraticBath.from_dict(json.loads(modelpath.read_text()));surface=base.DampedPeriodicHermiteSurface.from_dict(json.loads((angular/'damped_periodic_case9.json').read_text()))
    source=np.load(ROOT/'analytic_4D/native_source.npz');mass=source['masses_amu'];ref=source['reference_A']
    isotope=os.environ.get('IA_ODD_ISOTOPE','parent');mass_file=os.environ.get('IA_ODD_MASS_FILE');full_reference=os.environ.get('IA_ODD_FULL_REFERENCE');geometry_root=os.environ.get('IA_ODD_GEOMETRY_CACHE')
    if mass_file:mass=np.array(json.loads((ROOT/mass_file).read_text())['mass_sets'][isotope],float)
    if isotope!='parent' and not mass_file:raise ValueError('Explicit isotope mass set required')
    parity=np.load(ROOT/'analytic_4D/bath_source_polynomial.npz')['bath_parity'];explicit=np.flatnonzero(parity<0)
    if len(explicit)!=2 or np.sum(parity>0)!=15:raise ValueError('Expected the audited 15 even / 2 odd source partition')
    profile_provenance={}
    if kind=='profiled':
        from matrix_dvr.profiled_angular_quadrature import profiled_gaussian_fourier_quadrature
        profile_path=OUT/'volume_full_axis_profiles.npz';z=np.load(profile_path);profiles=[];offset=0
        for axis,count in enumerate(z['axis_counts']):
            x=z['q'][offset:offset+count,axis];v=z['values'][offset:offset+count,0];v=.5*(v+v[::-1]);profiles.append((x,v-v[len(v)//2]));offset+=count
        basis=profiled_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,degree,[nq]*3,fourier,nw,profiles=profiles)
        profile_provenance=dict(quadrature_kind=kind,profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
            quadrature_owner_sha256=hashlib.sha256(Path(inspect.getsourcefile(profiled_gaussian_fourier_quadrature)).read_bytes()).hexdigest())
    else:basis=base.pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,degree,[nq]*3,fourier,nw,fourier_representation=representation)
    q=basis['points'];N=len(q);center=int(np.argmin(np.linalg.norm(q,axis=1)))
    envelope_file=os.environ.get('IA_ODD_ENVELOPE');envelope_provenance={}
    if envelope_file:
        from matrix_dvr.correlated_angular_basis import correlate_angular_basis
        envelope=json.loads((ROOT/envelope_file).read_text());dressed=correlate_angular_basis(q,basis['values'],basis['momenta'],[.3]*3,envelope['covariance'],envelope['periodic_center_coupling']);basis.update(values=dressed['values'],momenta=dressed['momenta']);envelope_provenance=dict(envelope_file=envelope_file,envelope_sha256=hashlib.sha256((ROOT/envelope_file).read_bytes()).hexdigest(),envelope_owner_sha256=hashlib.sha256(Path(inspect.getsourcefile(correlate_angular_basis)).read_bytes()).hexdigest())
    request=dict(schema='matrix.benchmark.odd_bath_parent.v1',new_QM=0,angular_anharmonic_dimensions=4,explicit_harmonic_dimensions=2,adiabatic_even_dimensions=15,
        isotopologue=isotope,masses_amu=mass.tolist(),mass_file=mass_file,full_reference_file=full_reference,full_reference_sha256=None if not full_reference else hashlib.sha256((ROOT/full_reference).read_bytes()).hexdigest(),geometry_cache_source=geometry_root,model_file=str(modelpath),quadrature=[nq,nq,nq,nw],active_contracted_states=retained,total_quanta_cutoffs=cutoffs,
        active_total_degree=degree,fourier_order=fourier,minimum_surface_file=minimum_file,minimum_surface_sha256=None if not minimum_file else hashlib.sha256((ROOT/minimum_file).read_bytes()).hexdigest(),embedding=embedding,bath_order=bath_order,protocol_id='dvr-sparse-analytic-fit.v1',model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_field_sha256=hashlib.sha256((ROOT/'parent_cartesian_field.npz').read_bytes()).hexdigest(),coordinate_chart_sha256=hashlib.sha256((angular/'retained_bath_continued_margin0p1.json').read_bytes()).hexdigest(),
        owner_sha256={Path(inspect.getsourcefile(o)).name:hashlib.sha256(Path(inspect.getsourcefile(o)).read_bytes()).hexdigest() for o in
            (conditional_quadratic_bath,conditional_cartesian_frame,contract_active_quadratic_bath,base.cartesian_normal_frame,base.retained_tree_cartesian_jets,build_fields,mean_tree_bath_jets,base.pruned_gaussian_fourier_quadrature,base.orthonormalize_physical_measure,base.mass_eckart_cartesian_jet,base.cartesian_internal_rotation_metric,base.transverse_zero_point_energy_grid,type(model),type(model.response_field) if hasattr(model,'response_field') else type(model.force),type(model.matrix_log))+(() if minimum_surface is None else (type(minimum_surface),))},
        measure='physical weak form, frozen in the two oscillator displacements',
        metric_scope='Full six-coordinate zero-J metric at the oscillator origin; rotational linear vertices and their explicit positive Schur completion',
        nuclear_state_count=state_count,final_DeltaVib_ready=False,**profile_provenance,**envelope_provenance)
    if representation!='complex':request['fourier_representation']=representation
    replay_source=os.environ.get('IA_ODD_FIELD_REPLAY')
    if replay_source:
        if minimum_surface is None:raise ValueError('Field replay requires an explicit new minimum surface')
        replay_folder=ROOT/replay_source
        old_request=json.loads((replay_folder/'request.json').read_text())
        for key in ('model_sha256','coordinate_chart_sha256','embedding','bath_order','quadrature','masses_amu'):
            if old_request.get(key)!=request.get(key):raise ValueError('Incompatible field replay: '+key)
        for key in ('odd_bath_fields.py','mean_tree_bath.py','eckart_jet.py','full_metric.py','vibrational_adiabatic.py','response_bath.py','periodic_shepard.py'):
            if old_request['owner_sha256'].get(key)!=request['owner_sha256'].get(key):raise ValueError('Field replay kernel changed: '+key)
        request['field_replay']=dict(source=replay_source,
            request_sha256=hashlib.sha256((replay_folder/'request.json').read_bytes()).hexdigest(),
            fields_sha256=hashlib.sha256((replay_folder/'fields.npz').read_bytes()).hexdigest(),
            recomputed_fields=['BO'],retained_fields='Mass, metric, measure, transverse Hessian, ZPE and rotational vertices')
    if geometry_root:
        geometry_request_path=(ROOT/geometry_root).parent/'request.json';geometry_request=json.loads(geometry_request_path.read_text())
        for key in ('model_sha256','minimum_surface_sha256','coordinate_chart_sha256','embedding','bath_order','quadrature'):
            if geometry_request.get(key)!=request.get(key):raise ValueError('Incompatible shared geometry source: '+key)
        for key in ('odd_bath_fields.py','mean_tree_bath.py'):
            if geometry_request['owner_sha256'].get(key)!=request['owner_sha256'].get(key):raise ValueError('Shared geometry kernel changed: '+key)
        request['geometry_request_sha256']=hashlib.sha256(geometry_request_path.read_bytes()).hexdigest()
    if (folder/'request.json').exists() and json.loads((folder/'request.json').read_text())!=json.loads(json.dumps(request)):
        raise ValueError('Changed immutable odd-bath request')
    base.save(folder/'request.json',request)
    cache=folder/'fields.npz'
    if replay_source and not cache.exists():
        z=np.load(replay_folder/'fields.npz');replayed={k:z[k] for k in z.files}
        if replayed['q'].shape!=q.shape or not np.allclose(replayed['q'],q,rtol=0,atol=1e-13):raise ValueError('Field replay quadrature changed')
        replayed['BO']=minimum_surface.evaluate(q,allow_extrapolation=True)
        np.savez_compressed(cache,**replayed)
    if cache.exists():
        z=np.load(cache);fields={k:z[k] for k in z.files}
        if not np.allclose(fields['q'],q,atol=1e-13,rtol=0):raise ValueError('Odd-bath cache quadrature changed')
    else:
        chunks=folder/'chunks';chunks.mkdir(exist_ok=True);assembled={k:[] for k in ('G','volume','H2','ZPE15','BO','ar','br','rr')}
        for start in range(0,N,250):
            stop=min(start+250,N);path=chunks/f'{start:06d}.npz'
            if path.exists():z=np.load(path);batch={k:z[k] for k in z.files}
            else:
                batch=build_fields(chart,model,surface,mass,ref,q[start:stop],embedding=embedding,bath_order=bath_order,minimum_surface=minimum_surface,geometry_cache=(folder/'geometry_chunks'/f'{start:06d}.npz' if not geometry_root else ROOT/geometry_root/f'{start:06d}.npz'))
                temp=path.with_name(path.name+f'.{os.getpid()}.tmp.npz');np.savez_compressed(temp,**batch);temp.replace(path)
            for k in assembled:assembled[k].append(batch[k])
            state('building_six_coordinate_metric',completed=stop,total=N)
        fields={k:np.concatenate(value) for k,value in assembled.items()};fields['q']=q;np.savez_compressed(cache,**fields)
    weighted=base.orthonormalize_physical_measure(basis['values'],basis['momenta'],np.exp(fields['volume']-fields['volume'][center]))
    u,p=weighted['values'],weighted['momenta'];V=fields['BO']+fields['ZPE15']-fields['ZPE15'][center]
    G0=fields['G'][center,4:6,4:6];H0=fields['H2'][center]
    # Independent full-field reference check: the six odd coordinates contain
    # every odd harmonic mode, rather than constraining two of them.
    np.load(ROOT/'cartesian_normal_bath/predictive_hermite/support_predictions.npz')
    v=model.evaluate(np.zeros((1,4)));dg=v['force_first'][0];Hb=v['hessian'][0]
    Ha=surface.baseline.reference_hessian-dg.T@np.linalg.solve(Hb,dg) if minimum_surface is None else minimum_surface.baseline.reference_hessian
    H6=np.zeros((6,6));H6[:4,:4]=Ha;H6[4:,4:]=H0
    L=np.linalg.cholesky(fields['G'][center,:6,:6]);ev=np.linalg.eigvalsh(L.T@H6@L);odd_w=np.sign(ev)*np.sqrt(abs(ev))
    if full_reference:
        reference=np.load(ROOT/full_reference);order=np.array(bath_order);path=chart.path;ids=np.r_[np.arange(4),4+np.array([np.flatnonzero(path.bath_indices==k)[0] for k in order])]
        raw=path.cartesian_jet(np.zeros(4));canonical=base.mass_eckart_cartesian_jet(raw['geometry_A'],ref,mass,raw['tangent'][:,ids].reshape(9,3,21))
        full_metric=base.cartesian_internal_rotation_metric(canonical['coordinates_angstrom'],mass,canonical['tangents'])
        Lfull=np.linalg.cholesky(full_metric['kinetic_cm'][:21,:21]);eigen,Ufull=np.linalg.eigh(Lfull.T@reference['reference_H_full']@Lfull);w=np.sign(eigen)*np.sqrt(abs(eigen))
        modes=(canonical['tangents'].reshape(27,21)@Lfull@Ufull).T.reshape(21,9,3)
        _,_,axes=np.linalg.svd(canonical['coordinates_angstrom']-canonical['coordinates_angstrom'].mean(axis=0));normal=axes[-1]
        projection=np.einsum('sia,a->si',modes,normal);mask=np.einsum('si,i,si->s',projection,mass,projection)>.5*np.einsum('sia,i,sia->s',modes,mass,modes)
    else:
        parent=np.load(ROOT/'parent_cartesian_field.npz');w,modes=modes_from_hessian(mass,parent['F2'][np.tril_indices(27)],parent['coordinates_angstrom'])
        _,_,axes=np.linalg.svd(parent['coordinates_angstrom']-parent['coordinates_angstrom'].mean(axis=0));normal=axes[-1]
        projection=np.einsum('sia,a->si',modes.reshape(21,9,3),normal);mask=(projection**2).sum(axis=1)>.5*(modes.reshape(21,-1)**2).sum(axis=1)
    error=float(abs(odd_w-w[mask]).max())
    base.save(folder/'harmonic_reference_audit.json',dict(six_odd_frequencies_cm=odd_w,full_field_odd_frequencies_cm=w[mask],maximum_error_cm=error,new_QM=0))
    if error>.01:raise ValueError('Six-coordinate reference fails full odd-field harmonic conservation')
    common=dict(measure='weak',maximum_bytes=32*1024**3,assembly='tensor')
    state('contracting_odd_bath_reference')
    if not 1<=retained<=u.shape[1]:raise ValueError('Contracted state count must fit the angular trial space')
    if retained==u.shape[1]:C=np.eye(retained)
    else:
        initial=contract_active_quadratic_bath(u,p,fields['G'],V,fields['H2'],G0,H0,maximum_total_quanta=0,basis_overlap=weighted['overlap'],**common)
        active=initial.solve(min(retained+1,u.shape[1]-1));C=active['vectors'][:,:retained]
    if retained==u.shape[1]:uc=u;pc=p;gram=weighted['overlap']
    else:
        uc=u@C;pc=(p.reshape(-1,p.shape[-1])@C).reshape(len(p),p.shape[1],len(C.T));gram=C.conj().T@weighted['overlap']@C
    rows=[]
    for cutoff in cutoffs:
        state('solving_odd_bath',total_quanta=cutoff,active_states=retained)
        coupled=contract_active_quadratic_bath(uc,pc,fields['G'],V,fields['H2'],G0,H0,maximum_total_quanta=cutoff,
            active_rotation_bath_gradient_cm=fields['ar'],bath_rotation_bath_gradient_cm=fields['br'],rotation_bath_gradient_cm=fields['rr'],complete_rotational_metric=True,basis_overlap=gram,**common)
        states=coupled.solve(state_count);e=states['energies_cm'];row=dict(total_quanta=cutoff,dimension=coupled.hamiltonian_cm.shape[0],
            energies_cm=e,gaps_cm=e-e[0],eigen_residual_cm=states['eigen_residual_norm_cm'],final_DeltaVib_ready=False,new_QM=0)
        np.savez_compressed(folder/f'Q{cutoff}_states.npz',**states,active_expansion=C)
        if cutoff>=4:
            rot=coupled.rotational_tensor(e[0],states['vectors'][:,0]);row['rotational_tensor_MHz']=rot['tensor_cm']*29979.2458;row['rotational_response_residual_cm']=rot['response_residual_norm_cm']
        base.save(folder/f'Q{cutoff}_result.json',row);rows.append(row);print('RESULT',json.dumps(row,default=lambda a:a.tolist()),flush=True)
    base.save(folder/'results.json',rows);state('odd_bath_pilot_complete',result=str(folder/'results.json'))


if __name__=='__main__':
    try:main()
    except Exception as error:state('failed',error=str(error));raise
