"""Checkpointed full-response electronic spectrum for the TRINITY tool.

Frozen orbital input only: this workflow never invokes an SCF kernel. Saved
original-operator products are retained, verified and shared by all frequencies.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
import time
import numpy as np
from matrix_core.atomic_io import atomic_json_write
from .response_checkpoint import _digest,exclusive_response_run,ResponseActionArchive,atomic_npz


def _json(path,value):
    atomic_json_write(path,value,allow_nan=False)


def _frame(request):
    """Restore the retained identical-atom, real closed-shell response frame."""
    from pyscf import dft,gto
    from matrix_gaussian.fchk import _read_fchk_blocks
    from .reference_state import retain_response_orbitals
    cache,fchk=Path(request['cache']),Path(request['fchk'])
    source_hash=hashlib.sha256(fchk.read_bytes()).hexdigest()
    retained=retain_response_orbitals(cache/'reference-orbitals.npz',
        source_sha256=source_hash,allow_legacy=bool(request.get('initial_solutions')))
    c,energies,occupations,irreps=[retained[k] for k in
        ('coefficients','energies','occupations','irreps')]
    frame_hash=retained['reference_sha256']
    fields=_read_fchk_blocks(fchk)
    xyz=np.asarray(fields['Current cartesian coordinates']).reshape(-1,3)
    charges=np.asarray(fields['Atomic numbers'],int)
    if np.any(charges!=charges[0]):
        raise ValueError('This retained-frame loader requires identical cluster atoms')
    element=gto.mole._symbol(int(charges[0]))
    shells=[];offset=0
    for angular,count,atom in zip(fields['Shell types'],fields['Number of primitives per shell'],
                                 fields['Shell to atom map'],strict=True):
        if int(atom)!=1:break
        if int(angular)==-1:raise ValueError('SP shells are not supported by this retained loader')
        shells.append([abs(int(angular))]+[[float(x),float(y)] for x,y in zip(
            fields['Primitive exponents'][offset:offset+count],
            fields['Contraction coefficients'][offset:offset+count],strict=True)])
        offset+=count
    # Refuse silently reusing atom one's basis for a different shell layout.
    shell_atoms=np.asarray(fields['Shell to atom map'],int)
    for atom in range(2,len(xyz)+1):
        for key in ('Shell types','Number of primitives per shell'):
            a=np.asarray(fields[key])
            if not np.array_equal(a[shell_atoms==1],a[shell_atoms==atom]):
                raise ValueError('The retained atoms do not share the same shell layout')
    model=request['model']
    mol=gto.M(atom=list(zip([element]*len(xyz),xyz)),unit='Bohr',
        basis={element:shells},ecp={element:gto.basis.load_ecp(model['ecp'],element)},
        charge=int(model['charge']),spin=0,verbose=0,max_memory=int(request['memory_mb']))
    metric=float(np.max(abs(c.T@mol.intor_symmetric('int1e_ovlp')@c-np.eye(c.shape[1]))))
    if metric>2e-6 or np.any((occupations!=0)&(occupations!=2)):
        raise ValueError('Retained closed-shell AO frame failed qualification')
    co,cv=c[:,occupations==2],c[:,occupations==0]
    axis=int(request['axis'])
    if axis not in (0,1,2):raise ValueError('Cartesian dipole axis must be 0, 1 or 2')
    with mol.with_common_orig(xyz.mean(0)):
        dip=-np.einsum('pi,xpq,qa->xia',co,mol.intor_symmetric('int1e_r',comp=3),cv,optimize=True)
    sectors=irreps[occupations==2,None]^irreps[None,occupations==0]
    weights=np.bincount(sectors.ravel(),weights=dip[axis].ravel()**2)
    sector=int(weights.argmax())
    if weights.sum()<=0 or (weights.sum()-weights[sector])/weights.sum()>1e-6:
        raise ValueError('The complete dipole symmetry sector is not isolated')
    i,j=np.nonzero(sectors==sector);selected=i*cv.shape[1]+j;n=co.shape[1]*cv.shape[1]
    indices=np.r_[selected,n+selected];d=dip[axis,i,j]
    gaps=(energies[occupations==0][None,:]-energies[occupations==2,None])[i,j]
    mf=dft.RKS(mol).density_fit(auxbasis=model['auxiliary_basis'])
    mf.xc=model['functional'];mf.max_memory=int(request['memory_mb'])
    mf.mo_coeff,mf.mo_energy,mf.mo_occ=c,energies,occupations;mf.converged=True
    mf.grids.atom_grid=tuple(model['atom_grid']);mf.grids.prune=None;mf.small_rho_cutoff=0
    mf.grids.build()
    for omega,filename in [(None,'df-cderi.h5'),(float(model['range_separation']),'df-lr-cderi.h5')]:
        path=cache/filename
        if not path.is_file():raise ValueError('Completed DF integrals must be reused')
        if omega is None:mf.with_df._cderi=str(path)
        else:
            with mf.with_df.range_coulomb(omega) as obj:obj._cderi=str(path)
    return dict(mf=mf,indices=indices,full_dimension=2*n,rhs=np.r_[d,-d],
        observable=2*np.r_[d,d],diagonal=np.r_[gaps,-gaps],frame_sha256=frame_hash,
        source_sha256=source_hash,metric_error=metric,sector=sector)


def _retained_inverse_factory(frame, settings):
    """Restore the old response only as an inverse inside the full equation."""
    from matrix_gfn2.optical_response import FullOpticalResponseModel
    from matrix_gfn2.response_embedding import factorized_transition_projection
    from scipy.sparse.linalg import LinearOperator
    with np.load(settings['matrices'],allow_pickle=False) as data:
        minus,plus = data['minus'],data['plus']
    with np.load(settings['density'],allow_pickle=False) as data:
        old_co,old_cv = data['occupied'],data['virtual']
        old_i,old_j = data['occupied_index'],data['virtual_index']
        dipole = data['dipole']
        coordinates = data['coordinates_bohr']
    mf=frame['mf'];c=mf.mo_coeff;s=mf.mol.intor_symmetric('int1e_ovlp')
    if not np.allclose(coordinates,mf.mol.atom_coords(),rtol=0,atol=1e-10):
        raise ValueError('Retained response preconditioner belongs to another geometry')
    co,cv=c[:,mf.mo_occ==2],c[:,mf.mo_occ==0]
    selected=frame['indices'][:len(frame['rhs'])//2]
    i,j=np.divmod(selected,cv.shape[1])
    mapping=factorized_transition_projection(co.T@s@old_co,cv.T@s@old_cv,i,j,old_i,old_j)
    vertices=np.zeros((len(dipole),3));vertices[:,0]=np.sqrt(2)*dipole
    model=FullOpticalResponseModel((plus+minus)*.5,(plus-minus)*.5,vertices)
    model.restore_checkpoint(settings['checkpoint'])
    n=mapping.shape[0]
    def factory(shift):
        inverse=model.shifted_inverse(shift)
        def apply(value):
            value=np.asarray(value).reshape(2,n)
            local=np.array([mapping.rmatvec(v) for v in value])
            complement=value-np.array([mapping@v for v in local])
            answer=np.array([mapping@v for v in (inverse@local.ravel()).reshape(2,-1)])
            return answer.ravel()+complement.ravel()/(frame['diagonal']+shift)
        return LinearOperator((2*n,2*n),matvec=apply,dtype=complex)
    return factory


def run_retained_spectrum(request,*,spectrum_comparison=None):
    """Execute a frozen TRINITY spectrum request, or audit its existing space."""
    with ExitStack() as stack:
        stack.enter_context(exclusive_response_run(request['output']))
        return _run_retained_spectrum(request,stack,spectrum_comparison)


def _run_retained_spectrum(request,stack,spectrum_comparison):
    from pyscf import lib,tdscf
    from threadpoolctl import threadpool_limits
    from matrix_numerics.sternheimer import RecycledShiftedResponse,shifted_product_projection
    from .full_response import cached_full_response_action
    started=time.monotonic();out=Path(request['output']);out.mkdir(parents=True,exist_ok=True)
    threads=int(request['threads']);lib.num_threads(threads)
    mode=request.get('mode','run')
    if mode not in ('audit','qualify','run'):raise ValueError('Select audit, qualify or run')
    def progress(stage,**values):
        record=dict(stage=stage,elapsed_seconds=time.monotonic()-started,**values)
        _json(out/'progress.json',record);print(json.dumps(record,allow_nan=False),flush=True)
    progress('restoring frozen full-response frame',new_scf=False)
    frame=_frame(request);rhs=frame['rhs'];indices=frame['indices'];dimension=len(rhs)
    identity=dict(frame_sha256=frame['frame_sha256'],source_sha256=frame['source_sha256'],
        model=request['model'],sector=frame['sector'],axis=request['axis'],dimension=dimension,
        indices_sha256=_digest(indices))
    archive=out/'actions';archive.mkdir(exist_ok=True)
    identity_path=archive/'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
        raise ValueError('Output actions belong to another electronic frame')
    _json(identity_path,identity)
    pairs=[];seen=set()
    def load_pair(path,entry=None):
        with np.load(path,allow_pickle=False) as data:v,w=data['vector'],data['product']
        if (v.shape!=(dimension,) or w.shape!=v.shape or
                not np.isfinite(v).all() or not np.isfinite(w).all()):
            raise ValueError('Incompatible retained full-response product')
        key=_digest(v);product_hash=_digest(w)
        if entry and (key!=entry['vector_sha256'] or product_hash!=entry['product_sha256']):
            raise ValueError('Original action checksum failed')
        if key not in seen:pairs.append((v,w));seen.add(key)
    base=Path(request['cache'])/'operator-actions'
    if (base/'index.json').exists():
        index=json.loads((base/'index.json').read_text())
        if index['identity']['reference_sha256']!=frame['frame_sha256']:
            raise ValueError('Original operator actions belong to another orbital frame')
        for entry in index['entries']:load_pair(base/entry['file'],entry)
    elif not request.get('initial_solutions'):
        raise ValueError('Saved original products or explicitly identified initial solutions are required')
    imported_count=0
    for source in request.get('retained_action_directories',[]):
        directory=Path(source['path'])
        # Legacy imports require an explicit frozen list of file checksums.
        for entry in source['files']:
            path=directory/entry['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
                raise ValueError('Retained action file checksum failed')
            load_pair(path)
            imported_count+=1
    budget=int(request['max_products'])
    prior=archive/'index.json'
    if prior.exists() and imported_count+json.loads(prior.read_text())['next_sequence']>budget:
        raise ValueError('Budget is smaller than the retained product count')
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    saved=stack.enter_context(ResponseActionArchive(archive,
        reference_sha256=frame['frame_sha256'],operator_signature=signature,
        dimension=dimension,capacity=budget))
    for entry in saved.state['entries']:load_pair(archive/entry['file'],entry)
    # Count completed evaluations, including repeated validation vectors;
    # deduplication of the recycled space must not reset the acquisition budget.
    product_count=imported_count+saved.state['next_sequence']
    if budget<product_count:raise ValueError('Budget is smaller than the retained product count')
    grid=np.asarray(request['energies_eV'],float);damping=float(request['damping_hartree'])
    if grid.ndim!=1 or not len(grid) or np.any(grid<=0) or not np.isfinite(grid).all() or damping<=0:
        raise ValueError('Finite positive frequencies and damping required')
    shifts=-grid/27.211386245988-1j*damping
    reference=request['reference'];laser=int(np.argmin(abs(grid-float(reference['energy_eV']))))
    if abs(grid[laser]-reference['energy_eV'])>1e-12:raise ValueError('Reference frequency missing from grid')
    target=complex(*reference['alpha_au'])
    if abs(target)==0:raise ValueError('Nonzero reference polarizability required')
    progress('verified saved products loaded',products=product_count,total_pairs=len(pairs),dimension=dimension)

    def persist(v,w,backend,seconds):
        nonlocal product_count
        if product_count>=budget:raise RuntimeError('Product budget exhausted; retained state is resumable')
        v,w=np.asarray(v,complex),np.asarray(w,complex)
        saved.append(v,w)
        key=_digest(v)
        if key not in seen:pairs.append((v.copy(),w.copy()));seen.add(key)
        product_count+=1
        progress('exact full-response product saved',products=product_count,product_seconds=seconds,backend=backend)

    native=None
    def native_action(value):
        nonlocal native
        if native is None:
            td=tdscf.rks.TDDFT(frame['mf']);td.singlet=True;native,_=td.gen_vind()
        padded=np.zeros((2,frame['full_dimension']))
        padded[0,indices],padded[1,indices]=value.real,value.imag
        result=native(padded)
        return result[0,indices]+1j*result[1,indices]

    # Legacy complete-space solutions remain in their exact retained gauge.
    # Recompute their native image; never infer an operator product by assuming
    # the saved residual was zero, and never reconstruct an SCF reference.
    for seed in request.get('initial_solutions',[]):
        path=Path(seed['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=seed['sha256']:
            raise ValueError('Initial response-solution checksum failed')
        with np.load(path,allow_pickle=False) as data:
            vector=data[seed.get('vector_key','solution')]
            reference_id=str(data['reference_sha256'])
            wave=float(data['wavelength_nm'])
        if reference_id!=frame['frame_sha256'] or vector.shape!=(dimension,) or not np.isfinite(vector).all():
            raise ValueError('Initial solution belongs to another retained response frame')
        if _digest(vector) in seen:continue
        if mode=='audit':raise ValueError('Initial solutions need native qualification before audit')
        if product_count>=budget:raise RuntimeError('Product budget exhausted during initialization')
        start=time.monotonic();product=native_action(vector)
        persist(vector,product,'native qualification of retained complete-space solution',time.monotonic()-start)
        shift=-(1239.8419843320026/wave)/27.211386245988-1j*damping
        error=float(np.linalg.norm(product+shift*vector-rhs)/np.linalg.norm(rhs))
        progress('retained complete-space solution independently qualified',
                 wavelength_nm=wave,full_space_relative_residual=error)
        if error>1e-7:raise ValueError('Retained solution failed its native original-equation residual')

    convergence=request.get('convergence_comparison')
    if convergence and spectrum_comparison is None:
        raise ValueError('A TRINITY observable-convergence comparison is required')
    thresholds=([float(convergence['working_residual']),float(convergence['verification_residual'])]
                if convergence else [float(request['relative_residual_tolerance'])])
    if (any(not np.isfinite(t) or t<=0 for t in thresholds) or
            len(thresholds)==2 and thresholds[1]>=thresholds[0]):
        raise ValueError('Positive, strictly tightening convergence thresholds required')
    stage=0;comparison_spectra=[]
    comparison_path=out/'convergence-working-spectrum.npz'
    if convergence and comparison_path.exists():
        with np.load(comparison_path,allow_pickle=False) as data:
            if (not np.array_equal(data['energy_eV'],grid) or
                    str(data['operator_sha256'])!=signature or
                    float(data['damping_hartree'])!=damping or
                    float(data['relative_residual_tolerance'])!=thresholds[0]):
                raise ValueError('Convergence checkpoint belongs to another spectrum')
            comparison_spectra.append(data['alpha_au'].copy())
        stage=1

    def reduced():
        vectors=[];products=[]
        for v,w in pairs:
            for vv,ww in ((v.real,w.real),(v.imag,w.imag)):
                scale=np.linalg.norm(vv)
                if scale>1e-25:vectors.append(vv/scale);products.append(ww/scale)
        with threadpool_limits(limits=threads,user_api='blas'):
            q,aq,coeff,residual=shifted_product_projection(vectors,products,rhs,shifts)
            alpha=(frame['observable']@q)@coeff
        error=float(abs(alpha[laser]-target)/abs(target))
        record=dict(rank=q.shape[1],products=product_count,total_pairs=len(pairs),
            maximum_full_space_residual=float(residual.max()),worst_energy_eV=float(grid[residual.argmax()]),
            reference_relative_error=error,minimum_imaginary_alpha=float(alpha.imag.min()),
            relative_residual_tolerance=thresholds[stage],
            projected_gates_passed=bool(residual.max()<thresholds[stage] and
                error<reference['relative_tolerance'] and alpha.imag.min()>request['minimum_imaginary_alpha']))
        atomic_npz(out/'projected-spectrum.npz',energy_eV=grid,alpha_au=alpha,
                 full_space_relative_residual=residual,subspace_rank=q.shape[1])
        np.savetxt(out/'projected-spectrum.csv',np.c_[grid,alpha.real,alpha.imag,residual],delimiter=',',
            header='energy_eV,alpha_real_bohr3,alpha_imag_bohr3,full_space_relative_residual',comments='')
        _json(out/'spectrum-audit.json',record);progress('shared least-residual spectrum assessed',**record)
        return q,coeff,residual,record,alpha

    q,coeff,residual,record,alpha=reduced()
    if mode=='audit':return dict(record,complete=False,new_scf=False,mode=mode)
    progress('resuming exact MO contraction caches',directory=request['mo_cache'])
    options={'profile':True} if request.get('profile_contractions') else {}
    full,_,metadata=cached_full_response_action(frame['mf'],request['mo_cache'],**options)
    def selected(action,value):
        padded=np.zeros(frame['full_dimension'],dtype=complex);padded[indices]=value
        return np.asarray(action(padded))[indices]
    checks=[]
    for k in np.unique(np.linspace(0,len(pairs)-1,min(3,len(pairs)),dtype=int)):
        v,w=pairs[k];start=time.monotonic();got=selected(full,v)
        error=float(np.linalg.norm(got-w)/max(np.linalg.norm(w),1e-30))
        checks.append(dict(pair=int(k),relative_error=error,product_seconds=time.monotonic()-start))
        progress('MO action compared with retained native product',**checks[-1])
    qualified=bool(checks and max(x['relative_error'] for x in checks)<1e-8)
    kernel_report=dict(qualified=qualified,checks=checks,metadata=metadata)
    if options:kernel_report['component_seconds']=dict(full.timings)
    _json(out/'kernel-qualification.json',kernel_report)
    if not qualified:raise RuntimeError('Exact full X/Y contraction failed its native-product gate')
    if mode=='qualify':return dict(record,complete=False,new_scf=False,kernel=kernel_report,mode=mode)
    def action(value):
        if product_count>=budget:raise RuntimeError('Product budget exhausted; all products saved')
        start=time.monotonic();result=selected(full,value)
        persist(value,result,'qualified exact MO full X/Y',time.monotonic()-start)
        return result
    inverse_factory=None
    if request.get('retained_response_preconditioner'):
        inverse_factory=_retained_inverse_factory(frame,request['retained_response_preconditioner'])
        progress('retained response inverse restored for full-space preconditioning',new_scf=False)
    for block in range(int(request['max_blocks'])):
        if record['projected_gates_passed']:
            probes=[]
            for control in sorted({0,len(grid)-1,laser,int(residual.argmax())}):
                if product_count>=budget:break
                solution=q@coeff[:,control];start=time.monotonic();product=native_action(solution)
                error=float(np.linalg.norm(product+shifts[control]*solution-rhs)/np.linalg.norm(rhs))
                persist(solution,product,'independent native full X/Y',time.monotonic()-start)
                probes.append(dict(energy_eV=float(grid[control]),full_space_relative_residual=error))
            passed=(len(probes)==len({0,len(grid)-1,laser,int(residual.argmax())}) and
                    max(p['full_space_relative_residual'] for p in probes)<thresholds[stage])
            if passed:
                if convergence and stage==0:
                    comparison_spectra.append(alpha.copy())
                    atomic_npz(comparison_path,energy_eV=grid,alpha_au=alpha,
                        operator_sha256=np.asarray(signature),relative_residual_tolerance=thresholds[0],
                        damping_hartree=damping)
                    _json(out/'convergence-working-native-checks.json',dict(checks=probes))
                    stage=1
                    progress('working spectrum qualified; tightening for stability',
                             relative_residual_tolerance=thresholds[stage])
                    q,coeff,residual,record,alpha=reduced()
                    continue
                stability=None
                if convergence:
                    stability=spectrum_comparison(grid,comparison_spectra[0],alpha,convergence)
                    _json(out/'convergence-comparison.json',stability)
                return dict(record,complete=stability is None or stability['stable'],new_scf=False,
                    independent_native_checks=probes,convergence_comparison=stability,
                    kernel=kernel_report,elapsed_seconds=time.monotonic()-started)
            _json(out/'independent-native-checks.json',dict(passed=False,checks=probes))
        if product_count>=budget:break
        worst=int(residual.argmax());shift=shifts[worst]
        progress('refining worst spectrum frequency',block=block,energy_eV=float(grid[worst]))
        # Reuse the existing numerical owner with non-Hermitian recycling.
        # A bounded block lets every frequency benefit before one anchor finishes.
        solver=RecycledShiftedResponse(action,frame['diagonal'],target=float(-shift.real),
            space=min(q.shape[1],int(request['recycle_space'])),restart=int(request['restart']),
            max_cycles=1,initial_vectors=np.asarray([v for v,_ in pairs]),
            initial_products=np.asarray([w for _,w in pairs]),hermitian=False,
            preconditioner_strategy='least_residual',archive_capacity=max(len(pairs),int(request['recycle_space'])),
            inverse_factory=inverse_factory)
        with threadpool_limits(limits=threads,user_api='blas'):
            solution,status,product,stats=solver.solve(rhs,shift=shift,initial=q@coeff[:,worst],
                tolerance=min(float(request['anchor_tolerance']),thresholds[stage]))
        _json(out/f'block-{block:04d}.json',dict(energy_eV=float(grid[worst]),status=int(status),**stats))
        q,coeff,residual,record,alpha=reduced()
    return dict(record,complete=False,new_scf=False,status='budget_or_block_limit',kernel=kernel_report,
                elapsed_seconds=time.monotonic()-started)
