"""Reuse local-bath observables for nuclear states on identical quadratures."""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from frozen_angular_basis import replay_case_basis


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical contraction only')
    root=ROOT/'eckart_physical_mean_bath/parent';source=root/os.environ.get('IA_FAST_SOURCE','P4_q11_k3_w33_M245');cache=source/'variable_fast';z=np.load(cache/'integral.npz');grid=np.load(cache/'quadrature.npz')['q'];origin=np.asarray(z['reference_tensor_MHz']);tensors=z['tensor_MHz'];source_request=json.loads((source/'request.json').read_text())
    for name in os.environ['IA_FAST_REWEIGHT_CASES'].split(','):
        folder=root/name;request=json.loads((folder/'request.json').read_text())
        for key in ('model_sha256','minimum_surface_sha256','coordinate_chart_sha256','masses_amu','quadrature','embedding','bath_order'):
            if request[key]!=source_request[key]:raise ValueError('Incompatible local-bath cache: '+key)
        nq,_,_,nw=request['quadrature'];basis=replay_case_basis(ROOT,request)
        if not np.allclose(basis['points'],grid,rtol=0,atol=1e-13):raise ValueError('Different quadrature nodes')
        f=np.load(folder/'fields.npz');cutoff=max(request['total_quanta_cutoffs']);s=np.load(folder/f'Q{cutoff}_states.npz');center=np.argmin(np.linalg.norm(grid,axis=1));physical=orthonormalize_physical_measure(basis['values'],basis['momenta'],np.exp(f['volume']-f['volume'][center]));M=request['active_contracted_states'];nb=s['vectors'].shape[0]//M;wave=physical['values']@(s['active_expansion']@s['vectors'][:,0].reshape(M,nb));rho=np.sum(abs(wave)**2,axis=1);correction=np.einsum('g,gab->ab',rho,tensors)-origin
        out=folder/'variable_fast';out.mkdir(exist_ok=True);np.savez_compressed(out/'reweighted.npz',weights=rho,correction_MHz=correction);report=dict(case=name,source=str(cache),variable_fast_correction_MHz=correction.tolist(),normalization=float(rho.sum()),new_QM=0,final_DeltaVib_ready=False);base.save(out/'reweighted.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
