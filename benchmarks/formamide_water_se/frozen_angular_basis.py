"""Replay the exact saved numerical trial basis for an Ia calculation."""
import hashlib,inspect,json
from matrix_dvr.weighted_angular_galerkin import pruned_gaussian_fourier_quadrature
from matrix_dvr.correlated_angular_basis import correlate_angular_basis


def replay_case_basis(root,request):
    import numpy as np
    if request.get('quadrature_kind','gaussian')!='gaussian':raise ValueError('Saved Gaussian integration rule required')
    nq,_,_,nw=request['quadrature'];basis=pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,request.get('active_total_degree',4),[nq]*3,request.get('fourier_order',3),nw,fourier_representation=request.get('fourier_representation','complex'))
    if request.get('envelope_file'):
        path=root/request['envelope_file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=request['envelope_sha256']:raise ValueError('Frozen trial envelope changed')
        from pathlib import Path
        if hashlib.sha256(Path(inspect.getsourcefile(correlate_angular_basis)).read_bytes()).hexdigest()!=request['envelope_owner_sha256']:raise ValueError('Frozen trial envelope owner changed')
        spec=json.loads(path.read_text());dressed=correlate_angular_basis(basis['points'],basis['values'],basis['momenta'],[.3]*3,spec['covariance'],spec['periodic_center_coupling']);basis.update(values=dressed['values'],momenta=dressed['momenta'])
    return basis
