"""Matched full-field VPT2 plus six-coordinate DVR plus fast paired rotation."""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from matrix_trinity.coupled_bath_galerkin import contract_active_quadratic_bath,harmonic_bath_matrices
from matrix_trinity.projected_bath_rotation import dress_projected_fixed_bath_rotation


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical contraction only')
    root=ROOT/'physical_mean_bath';part=np.load(root/'partition.npz');rows=[]
    cases=os.environ.get('IA_ASSEMBLE_CASES','P4_q9_k3_w25_M80,P4_q11_k3_w33_M80').split(',')
    for name in cases:
        folder=root/'parent'/name;request=json.loads((folder/'request.json').read_text());nq,_,_,nw=request['quadrature'];request['active_contracted_states'];cutoff=max(request['total_quanta_cutoffs'])
        f=np.load(folder/'fields.npz');s=np.load(folder/f'Q{cutoff}_states.npz');saved=json.loads((folder/f'Q{cutoff}_result.json').read_text())
        basis=base.pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,4,[nq]*3,3,nw);q=basis['points'];center=np.argmin(np.linalg.norm(q,axis=1))
        physical=orthonormalize_physical_measure(basis['values'],basis['momenta'],np.exp(f['volume']-f['volume'][center]));C=s['active_expansion'];u=physical['values']@C;p=physical['momenta']@C
        G0=f['G'][center,4:6,4:6];H0=f['H2'][center];bath=harmonic_bath_matrices(G0,H0,cutoff);nb=len(bath['occupations']);psi=s['vectors'][:,0];matrix=psi.reshape(len(C.T),nb)
        coupled=contract_active_quadratic_bath(u,p,f['G'],f['BO']+f['ZPE15']-f['ZPE15'][center],f['H2'],G0,H0,maximum_total_quanta=cutoff,measure='weak',maximum_bytes=32*1024**3,assembly='tensor')
        pa=[];qa=[];coordinates=np.sin(q)
        for axis in range(4):
            P=u.conj().T@p[:,axis];P=.5*(P+P.conj().T);pa.append((P@matrix).ravel())
            Q=u.conj().T@(coordinates[:,axis,None]*u);qa.append((Q@matrix).ravel())
        for axis in range(2):
            pa.append((bath['momentum'][axis]@matrix.T).T.ravel());qa.append((bath['coordinate'][axis]@matrix.T).T.ravel())
        wave=u@matrix;rho=np.sum(abs(wave)**2,axis=1);q2=np.zeros((6,6));q2[:4,:4]=np.einsum('g,gs,gt->st',rho,coordinates,coordinates)
        for axis in range(2):
            action=(bath['coordinate'][axis]@wave.T).T
            mixed=np.einsum('gi,gi,gs->s',wave.conj(),action,coordinates).real;q2[:4,4+axis]=mixed;q2[4+axis,:4]=mixed
            for other in range(2):q2[4+axis,4+other]=np.vdot(matrix,(bath['coordinate_second'][axis,other]@matrix.T).T).real
        e=float(s['energies_cm'][0]);pair=dress_projected_fixed_bath_rotation(coupled.hamiltonian_cm,e,psi,np.stack(pa,axis=1),np.stack(qa,axis=1),q2,part['active_kinetic'],part['bath_kinetic'],part['bath_force'],part['coupling_a'],part['coupling_c_derivative'])
        intrinsic=np.asarray(saved['rotational_tensor_MHz']);paired=pair['paired_tensor_cm']*29979.2458;total=intrinsic+paired+part['remainder_tensor_MHz'];ABC=np.linalg.eigvalsh(total)[::-1];Be=np.linalg.eigvalsh(part['equilibrium_tensor_MHz'])[::-1]
        row=dict(case=name,energies_cm=s['energies_cm'][:6],intrinsic_rotational_tensor_MHz=intrinsic,paired_fast_tensor_MHz=paired,hybrid_rotational_tensor_MHz=total,hybrid_ABC_MHz=ABC,hybrid_DeltaVib_MHz=ABC-Be,coordinate_second_moments=q2,fast_pair_solver_max_relative_residual=float(pair['response_relative_residuals'].max()),new_QM=0,final_DeltaVib_ready=False)
        base.save(folder/'hybrid_pilot.json',row);rows.append(row);print(json.dumps(row,default=lambda a:a.tolist()),flush=True)
    base.save(root/'parent_hybrid_comparison.json',rows)


if __name__=='__main__':main()
