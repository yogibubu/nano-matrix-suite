"""Quadratic property controls from resident metric values, without QM nodes.

These finite-step interpolants reduce quadrature variance. Their coefficients
are NOT used as physical Taylor jets or reported molecular H31 coefficients.
Exact subtraction/addition leaves the complete metric operators unchanged.
"""
from pathlib import Path
import hashlib
import inspect
import json
import numpy as np
from rovib_kinetic_polynomial_control import CoefficientPolynomial
from matrix_dvr.full_metric import cartesian_internal_rotation_metric_grid


def property_controls(campaign,field):
    source=field.source;owners=(Path(__file__),Path(inspect.getfile(type(source.geometry))),Path(inspect.getfile(cartesian_internal_rotation_metric_grid)))
    key=hashlib.sha256((Path(campaign)/'reference.json').read_bytes()+field.coordinate_id.encode()+b''.join(p.read_bytes() for p in owners)).hexdigest()
    path=Path(campaign)/f'property_control_{key[:16]}.npz';receipt=path.with_suffix('.json');n=field.n
    if path.exists():
        if json.loads(receipt.read_text())['source_sha256']!=key:raise ValueError('property control cache differs')
        data=np.load(path);return CoefficientPolynomial(dict(zip(map(tuple,data['powers']),data['mixed']))),CoefficientPolynomial(dict(zip(map(tuple,data['powers']),data['rotation'])))
    h=.01;eye=np.eye(n);points=[np.zeros(n)];terms=[]
    for k in range(n):
        terms.append((k,k,len(points)));points.extend((h*eye[k],-h*eye[k]))
        for l in range(k):
            terms.append((k,l,len(points)));points.extend(h*np.array([eye[k]+eye[l],eye[k]-eye[l],-eye[k]+eye[l],-eye[k]-eye[l]]))
    g=field(np.array(points)).metric_cm;polynomials={tuple(np.zeros(n,int)):g[0]}
    for k,l,index in terms:
        powers=np.zeros(n,int);powers[k]+=1;powers[l]+=1
        if k==l:
            single=np.zeros(n,int);single[k]=1;polynomials[tuple(single)]=(g[index]-g[index+1])/(2*h)
            value=(g[index]+g[index+1]-2*g[0])/(2*h*h)
        else:value=(g[index]-g[index+1]-g[index+2]+g[index+3])/(4*h*h)
        polynomials[tuple(powers)]=value
    powers=np.array(sorted(polynomials));mixed=np.array([polynomials[tuple(p)][:n,n:] for p in powers])
    rotation=np.array([polynomials[tuple(p)][n:,n:] for p in powers])
    mixed[abs(mixed)<1e-10]=0.;rotation[abs(rotation)<1e-10]=0.
    np.savez_compressed(path,powers=powers,mixed=mixed,rotation=rotation)
    receipt.write_text(json.dumps(dict(source_sha256=key,step=h,coefficient_threshold_cm=1e-10,electronic_evaluations=0,
        scope=__doc__,coordinate_id=field.coordinate_id),indent=2)+'\n')
    return CoefficientPolynomial(dict(zip(map(tuple,powers),mixed))),CoefficientPolynomial(dict(zip(map(tuple,powers),rotation)))
