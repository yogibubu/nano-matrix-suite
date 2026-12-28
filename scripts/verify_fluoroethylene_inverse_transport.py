"""Nonstationary inverse-map force contractions, including fourth order."""
from pathlib import Path
import argparse
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import FluoroethyleneGeometry
from fit_curvilinear_fluoroethylene import inverse_torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign
    geometry=FluoroethyleneGeometry(json.loads((root/'reference.json').read_text()))
    import torch
    from torch.func import jacfwd
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    inverse=inverse_torch(geometry);zero=torch.zeros(12)
    j=jacfwd(inverse)(zero).detach().numpy()
    k=jacfwd(jacfwd(inverse))(zero).detach().numpy()
    force=np.array([13.,0.,0.,-7.,0.,3.,-11.,2.,5.,17.,-19.,23.])
    curvature=np.diag(np.arange(1.,13.)*17)
    ft=torch.tensor(force);ht=torch.tensor(curvature)
    def potential(q):
        qc=inverse(q)
        return ft@qc+.5*qc@ht@qc
    gr=jacfwd(potential)(zero).detach().numpy()
    hr=jacfwd(jacfwd(potential))(zero).detach().numpy()
    ji=np.linalg.inv(j)
    recovered_force=ji.T@gr
    recovered_curvature=ji.T@(hr-np.einsum('a,aij->ij',recovered_force,k))@ji
    force_error=float(np.max(abs(recovered_force-force)))
    curvature_error=float(np.max(abs(recovered_curvature-curvature)))
    omitted_curvature_error=float(np.max(abs(ji.T@hr@ji-curvature)))
    fourth_map=jacfwd(jacfwd(jacfwd(jacfwd(inverse))))(zero).detach().numpy()
    def linear_source(q):return ft@inverse(q)
    direct_fourth=jacfwd(jacfwd(jacfwd(jacfwd(linear_source))))(zero).detach().numpy()
    contraction=np.einsum('a,aijkl->ijkl',force,fourth_map)
    fourth_error=float(np.max(abs(direct_fourth-contraction)))
    omitted_fourth_error=float(np.max(abs(contraction)))
    rng=np.random.default_rng(113)
    qc=rng.uniform(-2.5,2.5,(48,12));s,_=geometry.valence(qc);x,_=geometry.embedded(s)
    qr=(x-geometry.origin).reshape(len(qc),18)@geometry.left.T
    roundtrip=float(np.max(abs(geometry.inverse_rectilinear(qr)-qc)))
    if max(force_error,curvature_error,fourth_error)>1e-9 or roundtrip>1e-9 or min(omitted_curvature_error,omitted_fourth_error)<1e-4:
        raise AssertionError((force_error,curvature_error,fourth_error,roundtrip))
    report=dict(host=host,passed=True,reference_force_nonzero=True,
        inverse_force_recovery_error_cm=force_error,inverse_curvature_recovery_error_cm=curvature_error,
        missing_force_contraction_curvature_error_cm=omitted_curvature_error,
        fourth_map_force_contraction_error_cm=fourth_error,missing_fourth_map_force_error_cm=omitted_fourth_error,
        wide_chart_roundtrip_error=roundtrip,
        scope='synthetic nonstationary coordinate-transport regression on the molecular chart; no electronic jobs')
    (root/'inverse_transport_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
