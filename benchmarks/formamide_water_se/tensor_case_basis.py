"""Exact saved angular basis in separable-table form, without a tall array."""
import hashlib
import inspect
import itertools
import json
from pathlib import Path

import numpy as np


def tensor_case_basis(root,request):
    from matrix_dvr.weighted_angular_galerkin import finite_gaussian_axis,pruned_gaussian_fourier_quadrature
    from matrix_dvr.correlated_angular_basis import correlate_angular_basis
    degree=request.get('active_total_degree',4);nq,_,_,nw=request['quadrature'];kw=request['fourier_order']
    axes=[finite_gaussian_axis(np.pi/2,.3,degree+1,nq) for _ in range(3)]
    periodic=pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,0,[1]*3,kw,nw,
        fourier_representation=request.get('fourier_representation','complex'))
    q=np.stack(np.meshgrid(*[a['points'] for a in axes],periodic['points'][:,3],indexing='ij'),axis=-1).reshape(-1,4)
    values=tuple(a['values'].T for a in axes)+(periodic['values'].T,)
    momenta=tuple(a['momenta'].T for a in axes)+(periodic['momenta'][:,3].T,)
    core=np.array([p for p in itertools.product(range(degree+1),repeat=3) if sum(p)<=degree])
    labels=np.array([(*p,k) for p in core for k in range(2*kw+1)])
    logarithm=np.zeros(len(q));gradient=np.zeros_like(q)
    if request.get('envelope_file'):
        path=root/request['envelope_file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=request['envelope_sha256']:
            raise ValueError('Frozen envelope differs')
        owner=Path(inspect.getsourcefile(correlate_angular_basis))
        if hashlib.sha256(owner.read_bytes()).hexdigest()!=request['envelope_owner_sha256']:
            raise ValueError('Frozen envelope derivative owner differs')
        spec=json.loads(path.read_text())
        dressed=correlate_angular_basis(q,np.ones((len(q),1)),np.zeros((len(q),4,1)),[.3]*3,
            spec['covariance'],spec['periodic_center_coupling'])
        logarithm=dressed['log_envelope_ratio'];gradient=dressed['log_envelope_gradient']
    return dict(points=q,core=core,labels=labels,values_axes=values,momenta_axes=momenta,
        log_envelope_ratio=logarithm,log_envelope_gradient=gradient)


def contract_tensor_case(root,request,fields,BO,out,progress):
    from matrix_trinity.tensor_active_metric import contract_active_metric_tensor
    from matrix_trinity.coupled_bath_galerkin import CoupledBathGalerkin
    from scipy.sparse import eye
    basis=tensor_case_basis(root,request)
    # LAPACK eigensolvers can reproduce Gaussian nodes with a few ulps of
    # difference across runtimes. Accept roundoff, never a different rule.
    tolerance=32*np.finfo(float).eps*max(1.,float(np.max(abs(fields['q']))))
    if not np.allclose(basis['points'],fields['q'],atol=tolerance,rtol=0):
        raise ValueError('Frozen quadrature differs')
    q=fields['q'];center=int(np.argmin(np.linalg.norm(q,axis=1)))
    amplitude=np.exp(.5*(fields['log_volume']-fields['log_volume'][center])+basis['log_envelope_ratio'])
    cache=out/'tensor_operators';cache.mkdir(parents=True,exist_ok=True)
    manifest=dict(request=request,BO_sha256=hashlib.sha256(np.ascontiguousarray(BO).tobytes()).hexdigest(),
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        tensor_owner_sha256=hashlib.sha256(Path(inspect.getsourcefile(contract_active_metric_tensor)).read_bytes()).hexdigest())
    path=cache/'request.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('Tensor operator checkpoint differs')
    path.write_text(json.dumps(manifest,indent=2)+'\n')
    if not (cache/'ready.json').exists():
        V=BO+fields['ZPE_cm']-fields['ZPE_cm'][center]
        operator,R=contract_active_metric_tensor(basis['core'],basis['values_axes'],basis['momenta_axes'],
            amplitude,basis['log_envelope_gradient'],fields['G'],V,progress=progress)
        np.save(cache/'H.npy',operator.hamiltonian_cm);np.save(cache/'R.npy',R)
        for a in range(3):
            np.save(cache/f'L{a}.npy',operator.linear_terms[a][0][0])
            for b in range(a,3):np.save(cache/f'Q{a}{b}.npy',operator.quadratic_terms[a][b][0][0])
        (cache/'ready.json').write_text(json.dumps(dict(hermiticity_error_cm=operator.hermiticity_error_cm)))
    else:
        H=np.load(cache/'H.npy');R=np.load(cache/'R.npy');I=eye(1,format='csr')
        linear=tuple(((np.load(cache/f'L{a}.npy'),I),) for a in range(3))
        quadratic=tuple(tuple(((np.load(cache/f'Q{min(a,b)}{max(a,b)}.npy'),I),) for b in range(3)) for a in range(3))
        operator=CoupledBathGalerkin(H,linear,quadratic,len(H),1,((0,),),0.,'exact saved tensor projection')
    return operator,R,basis,amplitude
