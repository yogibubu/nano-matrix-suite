"""Matched full-field VPT2 plus six-coordinate DVR plus fast paired rotation."""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from frozen_angular_basis import replay_case_basis
from matrix_trinity.coupled_bath_galerkin import contract_active_quadratic_bath,harmonic_bath_matrices
from matrix_trinity.projected_bath_rotation import dress_projected_fixed_bath_rotation
from matrix_trinity.projected_grid_actions import projected_grid_action


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical contraction only')
    root=ROOT/'eckart_physical_mean_bath';label=os.environ.get('IA_ODD_ISOTOPE','parent');part=np.load(root/'partitions'/label/'partition.npz');rows=[]
    cases=os.environ.get('IA_ASSEMBLE_CASES','P4_q9_k3_w25_M80,P4_q11_k3_w33_M80').split(',')
    for name in cases:
        folder=(root/'parent'/name if label=='parent' else root/'isotopes'/label/name);request=json.loads((folder/'request.json').read_text());nq,_,_,nw=request['quadrature'];request['active_contracted_states'];cutoff=max(request['total_quanta_cutoffs'])
        f=np.load(folder/'fields.npz');s=np.load(folder/f'Q{cutoff}_states.npz');saved=json.loads((folder/f'Q{cutoff}_result.json').read_text())
        basis=replay_case_basis(ROOT,request);q=basis['points'];center=np.argmin(np.linalg.norm(q,axis=1))
        physical=orthonormalize_physical_measure(basis['values'],basis['momenta'],np.exp(f['volume']-f['volume'][center]));C=s['active_expansion']
        if C.shape[0]==C.shape[1] and np.array_equal(C,np.eye(len(C))):u=physical['values'];p=physical['momenta'];gram=physical['overlap']
        else:
            u=physical['values']@C;pm=physical['momenta'];p=(pm.reshape(-1,pm.shape[-1])@C).reshape(len(pm),pm.shape[1],len(C.T));gram=C.conj().T@physical['overlap']@C
        G0=f['G'][center,4:6,4:6];H0=f['H2'][center];bath=harmonic_bath_matrices(G0,H0,cutoff);nb=len(bath['occupations']);psi=s['vectors'][:,0];matrix=psi.reshape(len(C.T),nb)
        coupled=contract_active_quadratic_bath(u,p,f['G'],f['BO']+f['ZPE15']-f['ZPE15'][center],f['H2'],G0,H0,maximum_total_quanta=cutoff,measure='weak',maximum_bytes=32*1024**3,assembly='tensor',basis_overlap=gram)
        pa=[];qa=[];coordinates=np.sin(q)
        for axis in range(4):
            pa.append(projected_grid_action(u,p[:,axis],matrix,hermitian=True).ravel())
            qa.append(projected_grid_action(u,u,matrix,field=coordinates[:,axis]).ravel())
        for axis in range(2):
            pa.append((bath['momentum'][axis]@matrix.T).T.ravel());qa.append((bath['coordinate'][axis]@matrix.T).T.ravel())
        wave=u@matrix;rho=np.sum(abs(wave)**2,axis=1);q2=np.zeros((6,6));q2[:4,:4]=np.einsum('g,gs,gt->st',rho,coordinates,coordinates)
        for axis in range(2):
            action=(bath['coordinate'][axis]@wave.T).T
            mixed=np.einsum('gi,gi,gs->s',wave.conj(),action,coordinates).real;q2[:4,4+axis]=mixed;q2[4+axis,:4]=mixed
            for other in range(2):q2[4+axis,4+other]=np.vdot(matrix,(bath['coordinate_second'][axis,other]@matrix.T).T).real
        e=float(s['energies_cm'][0]);pair=dress_projected_fixed_bath_rotation(coupled.hamiltonian_cm,e,psi,np.stack(pa,axis=1),np.stack(qa,axis=1),q2,part['active_kinetic'],part['bath_kinetic'],part['bath_force'],part['coupling_a'],part['coupling_c_derivative'])
        intrinsic=np.asarray(saved['rotational_tensor_MHz']);paired=pair['paired_tensor_cm']*29979.2458;total=intrinsic+paired+part['remainder_tensor_MHz'];extra={}
        grid=os.environ.get('IA_OBSERVABLE_GRID')
        if grid:
            directory=root/'observable_fields'/os.environ.get('IA_OBSERVABLE_CACHE_NAME',grid);provenance=json.loads((directory/'request.json').read_text())
            if provenance['model_sha256']!=request['model_sha256'] or provenance['reference_sha256']!=request['full_reference_sha256']:raise ValueError('Observable grid belongs to a different electronic model')
            cache=np.load(directory/label/'fields.npz')
            if not np.allclose(cache['q'],q,rtol=0,atol=1e-13) or not np.array_equal(cache['masses_amu'],request['masses_amu']):raise ValueError('Observable grid coordinates or isotope masses differ')
            fast=np.einsum('g,gab->ab',rho,cache['tensor_MHz'])-cache['reference_tensor_MHz'];covariance=np.empty((len(q),2,2))
            for i in range(2):
                for j in range(2):covariance[:,i,j]=np.einsum('gi,gi->g',wave.conj(),(bath['coordinate_second'][i,j]@wave.T).T).real
            inertia=np.einsum('gabij,gij->ab',cache['inertia_second_cm'],covariance)/4
            from matrix_dvr.periodic_hermite import periodic_surface_from_dict
            minimum=periodic_surface_from_dict(json.loads((ROOT/request['minimum_surface_file']).read_text()));H=np.zeros((6,6));H[:4,:4]=minimum.baseline.reference_hessian;H[4:,4:]=H0;L=np.linalg.cholesky(f['G'][center,:6,:6]);ev,V=np.linalg.eigh(L.T@H@L);A=L@V/np.sqrt(np.sqrt(abs(ev)))[None,:];positive=A[4:,ev>0];counter=np.einsum('abij,ik,jk->ab',cache['reference_inertia_second_cm'],positive,positive)/8;inertia=(inertia-counter)*29979.2458
            total+=fast+inertia;extra=dict(variable_fast_tensor_MHz=fast,odd_inertia_correction_MHz=inertia,observable_grid=str(directory),fast_cubic_policy='Full reference pure-fast native cubic held fixed; local Hessian and physical metric vary')
        ABC=np.linalg.eigvalsh(total)[::-1];Be=np.linalg.eigvalsh(part['equilibrium_tensor_MHz'])[::-1]
        row=dict(case=name,energies_cm=s['energies_cm'][:6],intrinsic_rotational_tensor_MHz=intrinsic,paired_fast_tensor_MHz=paired,hybrid_rotational_tensor_MHz=total,hybrid_ABC_MHz=ABC,hybrid_DeltaVib_MHz=ABC-Be,coordinate_second_moments=q2,fast_pair_solver_max_relative_residual=float(pair['response_relative_residuals'].max()),new_QM=0,final_DeltaVib_ready=False,**extra)
        base.save(folder/('hybrid_full_observables.json' if grid else 'hybrid_pilot.json'),row);rows.append(row);print(json.dumps(row,default=lambda a:a.tolist()),flush=True)
    base.save(root/f'{label}_hybrid_comparison.json',rows)


if __name__=='__main__':main()
