"""Audit full versus statically separated active/transverse reference kinetics."""
import argparse,json,os,hashlib
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('chart','source','reference','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--harmonic-tolerance-cm',type=float,default=1e-3);a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Verified compute host required')
    from scipy.linalg import eigh
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2
    from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
    from matrix_gaussian import read_gaussian_fchk
    cfg=json.loads(a.chart.read_text());tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])))
    q0=np.array(cfg['reference_values']);src=np.load(a.source);order=src['coordinate_order'];d=len(cfg['active_indices']);nv=len(order)
    if not np.array_equal(order[:d],cfg['active_indices']):raise ValueError('Full field must explicitly order active then transverse coordinates')
    H=src['hessian_hartree'][0]*219474.6313705;x=tree.geometry(q0);mass=np.array(read_gaussian_fchk(a.reference).masses_amu)
    native=tree.cartesian_jet(x);D=native['tangent'][:,order].reshape(len(mass),3,nv);DD=native['second'][:,order[:,None],order[None,:]].reshape(len(mass),3,nv,nv)
    e=mass_eckart_cartesian_jet(x,x,mass,D,DD);D=e['tangents'];M=np.einsum('i,ias,iat->st',mass,D,D)
    R=-np.linalg.solve(H[d:,d:],H[d:,:d]);T=np.eye(nv);T[d:,:d]=R;A=T.T@M@T;K=T.T@H@T
    def invroot(matrix):
        w,U=eigh(matrix)
        if min(w)<=0:raise ValueError('Positive reference mass metric required')
        return (U/np.sqrt(w))@U.T
    def frequencies(force,metric):
        w=eigh(force,metric/KINETIC_CM_AMU_ANGSTROM2,eigvals_only=True)
        if min(w)<=0:raise ValueError('Stable complete reference field required')
        return np.sqrt(w)
    sigma=np.linalg.svd(invroot(A[:d,:d])@A[:d,d:]@invroot(A[d:,d:]),compute_uv=False)
    full=frequencies(H,M);coupled=frequencies(K,A);active=frequencies(K[:d,:d],A[:d,:d]);bath=frequencies(K[d:,d:],A[d:,d:]);split=np.sort(np.r_[active,bath])
    error=float(abs(split-full).max());closure=float(abs(coupled-full).max())
    result=dict(new_QM=0,field_modes_removed=False,full_modes=nv,normalized_kinetic_cross_singular_values=sigma.tolist(),full_frequencies_cm=full.tolist(),
        static_mean_active_frequencies_cm=active.tolist(),constrained_bath_frequencies_cm=bath.tolist(),uncoupled_union_frequencies_cm=split.tolist(),
        maximum_uncoupled_harmonic_frequency_error_cm=error,coupled_harmonic_closure_error_cm=closure,
        harmonic_tolerance_cm=a.harmonic_tolerance_cm,uncoupled_reference_qualified=error<=a.harmonic_tolerance_cm,
        source_sha256={key:hashlib.sha256(getattr(a,key).read_bytes()).hexdigest() for key in ('chart','source','reference')},
        scope='Reference diagnostic of omitting active/transverse kinetic blocks; a rotational counterterm alone is not a coupled nuclear Hamiltonian')
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(a.output/'complete_reference.npz',full_force_cm=K,full_covariant_mass_metric=A,mean_transform=T,full_frequencies_cm=full)
    print(json.dumps(result),flush=True)
    if closure>1e-7:raise ValueError('Complete-field coordinate transformation fails harmonic closure')


if __name__=='__main__':main()
