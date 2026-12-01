#!/usr/bin/env python3
"""Fixed beta=.5: state diagnostics and virtual/basis convergence on Oracle."""
from dataclasses import replace
import argparse, json, platform
import qualify_tda_extent_correction as source
import qualify_tda_frozen_validation as classifier
from matrix_gfn2 import ImportedTDAOperator
from scipy.sparse.linalg import LinearOperator, eigsh
q,np=source.q,source.np
OUT=q.ROOT/'docs/reports/tda_extent_stability_20261022'
ARCH=source.AROM


def folder_for(system,basis):
    base=source.URACIL.parent if system=='uracil' else ARCH/system/'results'
    return base/('pbe0_avdz' if basis=='avdz' else 'pbe0_avtz')


def load(system,basis):
    folder=folder_for(system,basis);old=json.loads((folder/'result.json').read_text())
    ref=q.ImportedTDAReference.from_npz(folder/'reference.npz')
    mol=q.gto.M(atom=[(int(z),xyz) for z,xyz in zip(ref.atomic_numbers,ref.coordinates_bohr)],basis=old['basis'],cart=True,unit='Bohr',verbose=0)
    return old,replace(ref,radial_second_moment_ao=mol.intor('int1e_r2')),mol


def extra_diffuse():
    old,ref,mol=load('uracil','avdz');basis={}
    for element in set(mol.atom_symbol(i) for i in range(mol.natm)):
        shells=q.gto.basis.load('aug-cc-pVDZ',element)
        shells=[list(s) for s in shells]
        for angular in sorted(set(s[0] for s in shells)):
            exponents=sorted(set(float(row[0]) for s in shells if s[0]==angular for row in s[1:]))
            if len(exponents)<2:raise RuntimeError('No even-tempered ratio')
            shells.append([angular,[exponents[0]**2/exponents[1],1.]])
        basis[element]=shells
    dest=OUT/'uracil_extra';dest.mkdir(parents=True,exist_ok=True)
    q.write_json(dest/'basis.json',basis)
    m=q.gto.M(atom=mol.atom,unit='Bohr',basis=basis,cart=True,verbose=4,output=str(dest/'backend.log'),max_memory=40000)
    mf=q.dft.RKS(m);mf.xc='PBE0';mf.grids.level=3;mf.conv_tol=1e-10;mf.conv_tol_grad=3e-8;mf.max_cycle=200
    mf.chkfile=str(dest/'backend.chk');mf.kernel()
    if not mf.converged:mf=mf.newton();mf.max_cycle=100;mf.kernel()
    if not mf.converged:raise RuntimeError('Extra-diffuse SCF unconverged')
    s,f=mf.get_ovlp(),mf.get_fock();mf.mo_energy,mf.mo_coeff=mf.eig(f,s);mf.mo_occ=mf.get_occ(mf.mo_energy,mf.mo_coeff)
    aa=np.empty(m.nao_nr(),int)
    for a,(_,_,start,stop) in enumerate(m.aoslice_by_atom()):aa[start:stop]=a
    ref=q.ImportedTDAReference(model_id='uracil/PBE0/aug-cc-pVDZ+ET-diffuse/cart',atomic_numbers=m.atom_charges(),coordinates_bohr=m.atom_coords(),ao_atom=aa,overlap=s,fock=f,coefficients=mf.mo_coeff,orbital_energies_hartree=mf.mo_energy,occupations=mf.mo_occ,dipole_ao=-m.intor('int1e_r',comp=3),radial_second_moment_ao=m.intor('int1e_r2'))
    np.savez_compressed(dest/'reference.npz',**{k:v for k,v in vars(ref).items() if v is not None})
    q.write_json(dest/'scf.json',dict(converged=bool(mf.converged),energy_hartree=float(mf.e_tot),min_overlap_eigenvalue=float(np.linalg.eigvalsh(s)[0]),basis='aug-cc-pVDZ plus one uncontracted even-tempered diffuse shell per element/angular momentum: alpha_min^2/alpha_next; not named d-aug basis'))
    return old,ref,m


def solve(op):
    n=24;linear=LinearOperator((op.dimension,op.dimension),matvec=op.apply,matmat=op.apply_block,dtype=float)
    e,x=eigsh(linear,k=n,which='SA',tol=1e-10,ncv=128,maxiter=2000,v0=np.random.default_rng(0).normal(size=op.dimension))
    order=e.argsort();e,x=e[order],x[:,order].T
    res=np.linalg.norm(op.apply_block(x.T)-x.T*e,axis=0)
    if max(res)>1e-9:raise RuntimeError('Unconverged TDA')
    return e,x,res


def expand(op,x,nmo):
    nv=nmo-len(op.occupied);out=np.zeros((len(x),len(op.occupied),nv))
    out[:,:,op.virtual-len(op.occupied)]=x.reshape(len(x),*op.shape)
    return out.reshape(len(x),-1)


def components(op,x):
    gap=np.sum(x*x*op._gaps,axis=1)
    coulomb=2*np.sum((x@op._qov.T)*(x@op._gamma_qov.T),axis=1)
    energy=np.sum(x*op.apply_block(x.T).T,axis=1)
    return [dict(gap_ev=float(g*q.EV),coulomb_ev=float(j*q.EV),exchange_ev=float((a-g-j)*q.EV),sum_ev=float(a*q.EV)) for g,j,a in zip(gap,coulomb,energy)]


def diagnose(op,x,ref):
    co=ref.coefficients[:,op.occupied];cv=op.virtual_coefficients
    center=-np.einsum('mi,dmn,ni->d',co,ref.dipole_ao,co)/len(op.occupied)
    rr=ref.radial_second_moment_ao+2*np.einsum('d,dmn->mn',center,ref.dipole_ao)+(center@center)*ref.overlap
    qo=co.T@rr@co;qv=cv.T@rr@cv;v,u=np.linalg.eigh(qv);bound=float(np.linalg.eigvalsh(qo)[-1]);large=u[:,v>3*bound]
    records=[]
    for y in x.reshape(len(x),*op.shape):
        h,p=y@y.T,y.T@y;vals=np.linalg.svd(y,compute_uv=False)**2
        top=np.argsort((y*y).ravel())[-5:][::-1]
        records.append(dict(centered_particle_r2_bohr2=float(np.trace(p@qv)),centered_hole_r2_bohr2=float(np.trace(h@qo)),particle_large_extent_weight=float(np.trace(large.T@p@large)),large_extent_threshold_bohr2=3*bound,leading_nto_weight=float(vals[0]),top_configurations=[dict(occupied=int(op.occupied[i//op.shape[1]])+1,virtual=int(op.virtual[i%op.shape[1]])+1,weight=float(y.ravel()[i]**2)) for i in top]))
    return records


def calculate(system,basis):
    q.lib.num_threads(8);dest=OUT/f'{system}_{basis}';dest.mkdir(parents=True,exist_ok=True)
    def stage(s):q.write_json(dest/'status.json',dict(stage=s))
    stage('load reference' if basis!='extra' else 'extra-diffuse ground-state SCF')
    old,ref,mol=extra_diffuse() if basis=='extra' else load(system,basis)
    nmo=ref.coefficients.shape[1];no=int(sum(ref.occupations>1));full=float((ref.orbital_energies_hartree.max()-ref.orbital_energies_hartree[no-1])*q.EV+1)
    record=dict(system=system,basis=basis,nmo=nmo,nocc=no,full_window_ev=full,trials=[],reference_model=ref.model_id)
    cache={}
    for beta in (0.,.5):
        stage(f'full beta={beta}')
        op=ImportedTDAOperator(ref,parameters=q.OhnoTDAParameters(.225,extent_exchange_damping=beta,extent_filter_space="retained"),selection=q.ImportedTDASelection(full))
        # Fresh solves validate the current production path; historical files remain read-only.
        e,x,res=solve(op);cache[beta]=(op,e,x)
        targets=[{k:v for k,v in t.items() if k not in ('reference_root','eligible_roots','resolved','descriptor','symmetry')} for t in old['assignments']]
        assignments,desc,sym=classifier.assign_targets(mol,ref,x,targets)
        record['trials'].append(dict(beta=beta,window='full',virtuals=op.shape[1],energies_ev=(e*q.EV).tolist(),residual_max_hartree=float(max(res)),assignments=assignments,descriptors=desc,components=components(op,x),extent_diagnostics=diagnose(op,x,ref)))
        np.savez_compressed(dest/f'full_beta_{beta:g}.npz',amplitudes=x,energies_hartree=e)
        q.write_json(dest/'partial.json',record)
    a0,e0,x0=cache[0.];a1,e1,x1=cache[.5]
    record['filter_matches']=q.assignment(x1,x0,e1*q.EV,e0*q.EV)
    # Frozen original eigenvectors isolate the operator change from relaxation/mixing.
    record['filtered_operator_on_undamped_states']=components(a1,x0)
    record['baseline_operator_on_filtered_states']=components(a0,x1)
    for window in (10.,20.,40.,80.):
        stage(f'window={window}')
        op=ImportedTDAOperator(ref,parameters=q.OhnoTDAParameters(.225,extent_exchange_damping=.5,extent_filter_space="retained"),selection=q.ImportedTDASelection(window))
        e,x,res=solve(op);fullx=expand(op,x,nmo)
        rec=dict(beta=.5,window=window,virtuals=op.shape[1],energies_ev=(e*q.EV).tolist(),residual_max_hartree=float(max(res)),matches=q.assignment(fullx,x1,e*q.EV,e1*q.EV))
        # Filtering after truncation need not equal projection of the full filtered model.
        retained=op.virtual-no;ii=(np.arange(no)[:,None]*(nmo-no)+retained).ravel();probe=np.random.default_rng(19).normal(size=(op.dimension,2))
        embedded=np.zeros((a1.dimension,2));embedded[ii]=probe
        rec['filter_projection_operator_difference_hartree']=float(np.max(np.abs(op.apply_block(probe)-a1.apply_block(embedded)[ii]))/np.max(np.abs(probe)))
        record['trials'].append(rec);q.write_json(dest/'partial.json',record)
    record['complete']=True;q.write_json(dest/'result.json',record);stage('complete')


def cross(system,left,right):
    def get(b):
        if b=='extra':
            old,ref,m=load(system,'avdz');basis=json.loads((OUT/'uracil_extra/basis.json').read_text());m=q.gto.M(atom=m.atom,basis=basis,cart=True,unit='Bohr',verbose=0)
            ref=q.ImportedTDAReference.from_npz(OUT/'uracil_extra/reference.npz');return ref,m
        _,ref,m=load(system,b);return ref,m
    r1,m1=get(left);r2,m2=get(right);no=int(sum(r1.occupations>1));s=q.gto.intor_cross('int1e_ovlp',m1,m2)
    oo=r1.coefficients[:,:no].T@s@r2.coefficients[:,:no];vv=r1.coefficients[:,no:].T@s@r2.coefficients[:,no:]
    out=[]
    for beta in (0.,.5):
        a=np.load(OUT/f'{system}_{left}/full_beta_{beta:g}.npz');b=np.load(OUT/f'{system}_{right}/full_beta_{beta:g}.npz')
        x=a['amplitudes'].reshape(24,no,-1);y=b['amplitudes'].reshape(24,no,-1)
        mapped=np.einsum('ij,kjb,ab->kia',oo,y,vv,optimize=True).reshape(24,-1)
        out.append(dict(beta=beta,matches=q.assignment(x.reshape(24,-1),mapped,a['energies_hartree']*q.EV,b['energies_hartree']*q.EV)))
    q.write_json(OUT/f'{system}_{left}_{right}_overlap.json',dict(system=system,left=left,right=right,measure='Unnormalized cross-basis transition-density overlap; occupied and virtual cross-AO metrics retained',trials=out))


if __name__=='__main__':
    if not platform.node().startswith('oracle'):raise SystemExit('Run calculations on Oracle')
    p=argparse.ArgumentParser();p.add_argument('--system',required=True);p.add_argument('--basis');p.add_argument('--cross',nargs=2);a=p.parse_args()
    if a.cross:cross(a.system,*a.cross)
    else:calculate(a.system,a.basis)
