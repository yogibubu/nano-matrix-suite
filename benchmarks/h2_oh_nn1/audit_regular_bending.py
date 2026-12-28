"""Independent coordinate-jet and kinetic-metric checks for the actual sections."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import MASS,save,verified_host
from qualify_coupled_bend import setup
import numpy as np
import torch
from scipy.linalg import eigh,null_space
from matrix_dvr.eckart_jet import local_eckart_rotation_torch,audit_coordinate_jet
from matrix_dvr.full_metric import cartesian_internal_rotation_metric,KINETIC_CM_AMU_ANGSTROM2


def audit(chart,q,E,model):
    raw=chart.jet(q,transform=E);x=raw['coordinates_angstrom'];center=np.average(x,axis=0,weights=MASS)
    qt=torch.tensor(q,dtype=torch.float64);et=torch.tensor(E,dtype=torch.float64);mt=torch.tensor(MASS,dtype=torch.float64)
    reference=torch.tensor(x-center,dtype=torch.float64)
    def aligned(delta):
        y=chart.geometry_torch(qt+et@delta);y=y-torch.sum(mt[:,None]*y,axis=0)/mt.sum()
        return y@local_eckart_rotation_torch(y,reference,mt)
    zero=torch.zeros(E.shape[1],dtype=torch.float64)
    first=torch.func.jacfwd(aligned)(zero).numpy();second=torch.func.jacfwd(torch.func.jacfwd(aligned))(zero).numpy()
    def independent(delta):
        y=chart.geometry(q+E@delta);y-=np.average(y,axis=0,weights=MASS)
        U,s,Vh=np.linalg.svd((y*MASS[:,None]).T@(x-center))
        return (y@U@np.diag([1.,1.,np.linalg.det(U@Vh)])@Vh).ravel()
    check=audit_coordinate_jet(independent,first.reshape(12,-1),second.reshape(12,E.shape[1],E.shape[1]),
        step=5e-5,first_tolerance=2e-6,second_tolerance=2e-4)
    a=cartesian_internal_rotation_metric(x,MASS,raw['tangents'],raw['second_derivatives'])
    b=cartesian_internal_rotation_metric(x,MASS,first,second)
    d=E.shape[1];_,g,H=model.cartesian_jet(x)
    def pull(J,K):return J.reshape(12,d).T@H@J.reshape(12,d)+np.einsum('i,ijk->jk',g,K.reshape(12,d,d))
    check.update(kinetic_metric_max_absolute_difference_cm=float(np.max(abs(a['kinetic_cm'][:d,:d]-b['kinetic_cm'][:d,:d]))),
        log_volume_gradient_max_absolute_difference=float(np.max(abs(a['log_volume_gradient']-b['log_volume_gradient']))),
        volume_relative_difference=float(abs(np.linalg.det(a['covariant_metric'])/np.linalg.det(b['covariant_metric'])-1)),
        nonstationary_potential_pullback_difference_cm=float(np.max(abs(pull(raw['tangents'],raw['second_derivatives'])-pull(first,second)))),
        minimum_full_covariant_metric_eigenvalue=float(np.min(np.linalg.eigvalsh(a['covariant_metric']))))
    check['passed']=bool(check['passed'] and check['kinetic_metric_max_absolute_difference_cm']<1e-7
        and check['log_volume_gradient_max_absolute_difference']<1e-8 and check['volume_relative_difference']<1e-9
        and check['nonstationary_potential_pullback_difference_cm']<1e-6)
    return check


def run(output):
    verified_host();rows=[]
    for arc in (0.,-1.):
        chart,model,q,E,c=setup(output,arc)
        checks=[]
        for label,point in [('reference',q),('linear',q+E@(-q[4:])),('mixed_displacement',q+E@np.array([.05,.03]))]:
            r=audit(chart,point,E,model);r.update(point=label);checks.append(r)
        jet=chart.jet(q);x=jet['coordinates_angstrom'];J=jet['tangents'].reshape(12,6)
        _,g,H=model.cartesian_jet(x);K=J.T@H@J+np.einsum('i,ijk->jk',g,jet['second_derivatives'].reshape(12,6,6))
        metric=cartesian_internal_rotation_metric(x,MASS,jet['tangents'])['covariant_metric']
        horizontal=metric[:6,:6]-metric[:6,6:]@np.linalg.solve(metric[6:,6:],metric[6:,:6])
        N=null_space(c[None]);e=eigh(N.T@K@N,N.T@horizontal@N,eigvals_only=True)
        freq=np.sign(e)*np.sqrt(abs(e)*KINETIC_CM_AMU_ANGSTROM2)
        rows.append(dict(arc_A_sqrt_amu=arc,checks=checks,all_coordinate_and_metric_checks_passed=all(r['passed'] for r in checks),
            full_five_transverse_frequencies_cm=freq,negative_frequencies_clipped=False,IRC_plane_residual=float(max(abs(c@E)))))
    save(output/'coupled_bend/coordinate_audit.json',dict(profiles=rows,source_evaluations=0,
        transformed_source_quartic_used_for_VPT2=False,source_field_replaced=False))
    for r in rows:print(r['arc_A_sqrt_amu'],r['all_coordinate_and_metric_checks_passed'],r['full_five_transverse_frequencies_cm'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
