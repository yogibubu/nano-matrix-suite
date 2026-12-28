"""Registered Eckart jets and independent 12D metric/measure covariance."""
from pathlib import Path
from itertools import product
import argparse
import hashlib
import inspect
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import FluoroethyleneGeometry


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host()
    record=json.loads((a.campaign/'reference.json').read_text());g=FluoroethyleneGeometry(record)
    import torch
    from torch.func import jacfwd
    from matrix_dvr.eckart_jet import local_eckart_rotation_torch,audit_coordinate_jet
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    mass=torch.tensor(g.masses);ref=torch.tensor(g.origin);s0=torch.tensor(g.internal)
    fixed=torch.tensor(g.native_to_reference)
    def embedding(s):
        z=s[0]*0;cc=s[0]
        def vector(radius,theta,phi,zsign):
            return radius*torch.stack((torch.sin(theta)*torch.cos(phi),torch.sin(theta)*torch.sin(phi),zsign*torch.cos(theta)))
        c=torch.stack((z,z,cc))
        x=torch.stack((torch.stack((z,z,z)),c,
            c+vector(s[3],s[7],s[10],-1),vector(s[1],s[5],z,1),
            vector(s[2],s[6],torch.pi+s[9],1),
            c+vector(s[4],s[8],torch.pi+s[10]+s[11],-1)))
        x=x-(x*mass[:,None]).sum(0)/mass.sum()
        x=x@fixed
        return x@local_eckart_rotation_torch(x,ref,mass)
    first=jacfwd(embedding)(s0).detach().numpy()
    second=jacfwd(jacfwd(embedding))(s0).detach().numpy()
    audit=audit_coordinate_jet(lambda delta:g.embedded(g.internal+delta)[0].reshape(-1),
        first.reshape(18,12),second.reshape(18,12,12),step=1e-4)
    first_error=float(np.max(abs(g.embedded(g.internal)[1][0]-first)))
    def normal_embedding(q):
        u=torch.tensor(g.chart_origin)+torch.tensor(g.normal_chart)@q
        s=torch.cat((torch.exp(u[:5]),2*torch.atan(torch.exp(u[5:9])),u[9:]))
        return embedding(s)
    jn=jacfwd(normal_embedding)(torch.zeros(12)).detach().numpy()
    kn=jacfwd(jacfwd(normal_embedding))(torch.zeros(12)).detach().numpy()
    normal_audit=audit_coordinate_jet(lambda q:g.embedded(g.valence(q)[0])[0].reshape(-1),
        jn.reshape(18,12),kn.reshape(18,12,12),step=1e-4)
    rng=np.random.default_rng(20261120);q=rng.normal(size=(8,12))*.06
    qr,cmetric,ell=g.curvilinear(q);_,rmetric,_=g.rectilinear(qr)
    inverse_error=float(np.max(abs(g.inverse_rectilinear(qr)-q)))
    s,js=g.valence(q);x,j=g.embedded(s);j=np.einsum('paik,pkl->pail',j,js)
    jac=np.einsum('ij,pjk->pik',g.left,j.reshape(len(q),18,12))
    cot=np.broadcast_to(np.eye(15),(len(q),15,15)).copy();cot[:,:12,:12]=np.linalg.inv(jac)
    covariance=float(np.max(abs(cmetric['kinetic_cm']-cot@rmetric['kinetic_cm']@cot.swapaxes(-1,-2))))
    finite=np.stack([(g.embedded(s+np.eye(12)[i]*1e-5)[0]-g.embedded(s-np.eye(12)[i]*1e-5)[0])/2e-5 for i in range(12)],axis=-1)
    fd_error=float(np.max(abs(finite-g.embedded(s)[1])))
    density=np.prod(s[:,:5]**3,axis=1)*np.prod(np.sin(s[:,5:9])**2,axis=1)
    ratio=np.sqrt(np.linalg.det(cmetric['covariant_metric']))/density
    density_error=float(np.ptp(ratio)/np.mean(ratio))
    # Separate determinant derivatives check the transported density gradient.
    def log_volume(points):
        _,metric,_=g.curvilinear(points)
        return .5*np.linalg.slogdet(metric['covariant_metric'])[1]
    ell_fd=np.column_stack([(log_volume(q+np.eye(12)[i]*1e-5)-log_volume(q-np.eye(12)[i]*1e-5))/2e-5 for i in range(12)])
    ell_error=float(np.max(abs(ell_fd-ell)))
    corners=np.array(list(product((-1,1),repeat=12)))
    domains=[]
    for width in (2.5,3.,3.5,4.):
        val,_=g.valence(width*corners)
        metric=g.curvilinear(width*corners)[1]['kinetic_cm']
        eigenvalues=np.linalg.eigvalsh(metric)
        torsion_range=np.max(abs(val[:,9:]),axis=0)
        domains.append(dict(half_width=width,minimum_bond_bohr=float(val[:,:5].min()),
            minimum_angle_radian=float(val[:,5:9].min()),maximum_angle_radian=float(val[:,5:9].max()),
            maximum_absolute_local_torsions_radian=torsion_range.tolist(),
            minimum_full_metric_eigenvalue_cm=float(eigenvalues.min()),
            regular=bool(np.all(val[:,:5]>0) and np.all(val[:,5:9]>0) and np.all(val[:,5:9]<np.pi)
                and np.all(torsion_range<np.pi) and eigenvalues.min()>0)))
    passed=bool(audit['passed'] and normal_audit['passed'] and first_error<1e-9 and fd_error<1e-8 and covariance<1e-7 and density_error<1e-10 and ell_error<1e-7
        and all(domain['regular'] for domain in domains) and inverse_error<1e-9)
    report=dict(host=host,registered_owner='matrix_dvr.eckart_jet.local_eckart_rotation_torch',
        reference_sha256=hashlib.sha256((a.campaign/'reference.json').read_bytes()).hexdigest(),
        geometry_source_sha256=hashlib.sha256(Path(inspect.getfile(FluoroethyleneGeometry)).read_bytes()).hexdigest(),
        eckart_owner_sha256=hashlib.sha256(Path(inspect.getfile(local_eckart_rotation_torch)).read_bytes()).hexdigest(),
        eckart_jet_audit=audit,normal_coordinate_jet_audit=normal_audit,chart=g.chart_kind,
        analytic_first_jet_error=first_error,finite_first_jet_error=fd_error,
        complete_metric_covariance_error_cm=covariance,density_ratio_relative_range=density_error,
        inverse_coordinate_roundtrip_error=inverse_error,
        log_volume_gradient_finite_error=ell_error,domain_checks=domains,passed=passed)
    (a.campaign/'geometry_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not passed:raise SystemExit('twelve-coordinate geometric field qualification failed')


if __name__=='__main__':main()
