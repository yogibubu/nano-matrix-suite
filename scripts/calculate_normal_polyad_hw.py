"""Perturbative molecular polyads from saved bare normal-coordinate jets.

No new electronic data; remote-only, exact finite Taylor virtual closure.
The retained polyad is an explicit input, never a fitted HW factor.
"""
from pathlib import Path
from dataclasses import replace
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import eigh
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.normal_rovib import (curvilinear_normal_operators,
    rectilinear_watson_metric_jets,h31_contact_matrix)
from matrix_trinity.occupation_operators import ladder_polynomial_from_qp
from matrix_trinity.normal_polyad_hw import polyad_taylor_dipole_orders
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.herman_wallis import body_fixed_direction_cosines


def load(path):
    d=np.load(path);w=d['w'];n=len(w);g=[d[f'G{i}'] for i in range(3)]
    # Gaussian and the full-metric owner use slightly different rounded
    # kinetic conversion constants. Transport the actual coordinates, not
    # just G0, to the exact common normal scaling required by the algebra.
    scale=(np.diag(g[0])[:n]/w)**.25
    w=w*scale**2
    def derivative(value,start):
        result=np.array(value,copy=True)
        for axis in range(start,result.ndim):
            shape=[1]*result.ndim;shape[axis]=n
            result*=scale.reshape(shape)
        return result
    factors=np.r_[1/scale,np.ones(3)]
    g=[derivative(value,2)*factors.reshape((n+3,1)+(1,)*i)
       *factors.reshape((1,n+3)+(1,)*i) for i,value in enumerate(g)]
    forces={i:derivative(d[f'F{i}'],0) for i in (3,4)}
    dipoles=tuple(derivative(d[f'd{i}'],1) for i in range(4))
    checks={'normal_coordinate_scale_max_change':float(np.max(abs(scale-1)))}
    ref=path.parent/'reference.json'
    chars=np.array(json.loads(ref.read_text())['mode_reflection_characters']) if ref.exists() else None
    def symmetry(value,components=None):
        if chars is None:return value
        signs=np.array(1) if components is None else np.asarray(components)
        for _ in range(value.ndim-(components is not None)):signs=signs[...,None]*chars
        removed=float(np.max(abs(value[signs==-1]),initial=0))
        if removed>1e-6:raise ValueError(('field symmetry qualification failed',removed))
        checks['forbidden_field_roundoff_max']=max(removed,checks.get('forbidden_field_roundoff_max',0))
        result=value.copy();result[signs==-1]=0;return result
    forces={i:symmetry(v) for i,v in forces.items()}
    dipoles=tuple(symmetry(v,[1,1,-1]) for v in dipoles)
    if str(d['kind'])=='rectilinear-watson':
        mu=tuple(x[n:,n:] for x in g)
        z=-np.einsum('ibk,ba->aik',g[1][:n,n:],np.linalg.inv(mu[0]))
        z=z.swapaxes(1,2)*np.sqrt(w[:,None]/w[None,:])[None]
        z=.5*(z-z.swapaxes(-1,-2))
        exact=rectilinear_watson_metric_jets(w,mu,z)
        checks['Watson_jet_max_error_cm']=max(float(np.max(abs(a-b))) for a,b in zip(g,exact))
        checks['Watson_scalar_error_cm']=float(abs(float(d['podolsky'])+np.trace(mu[0])/8))
        if checks['Watson_jet_max_error_cm']>1e-4 or checks['Watson_scalar_error_cm']>1e-5:
            raise ValueError(('physical Watson limit failed',checks))
        g=exact
    o=curvilinear_normal_operators(w,forces[3],forces[4],g,
        dipoles,podolsky_cm=float(d['podolsky']),
        coordinate_id=str(path.resolve()),provenance=str(d['provenance']))
    o=replace(o,coordinate_kind=str(d['kind']))
    # Keep the acquired residual force and the corresponding pulled-back
    # curvature. The map-order-four force contraction is already in F4.
    corrections={}
    if 'F1' in d:
        f1=symmetry(derivative(d['F1'],0))
        linear=[(value,(('q',i),)) for i,value in enumerate(f1) if value]
        curvature=symmetry(derivative(d['F2'],0))-np.diag(w)
        quadratic=[(.5*curvature[i,j],(('q',i),('q',j))) for i in range(n) for j in range(n) if curvature[i,j]]
        corrections=dict(reference_linear_potential=ladder_polynomial_from_qp(n,linear,coordinate_id=o.coordinate_id),
            reference_curvature_correction=ladder_polynomial_from_qp(n,quadratic,coordinate_id=o.coordinate_id))
        checks['residual_force_retained_cm']=float(np.max(abs(d['F1'])))
    return o,checks,corrections


def encoded(a):
    a=np.asarray(a);return dict(real=a.real.tolist(),imag=a.imag.tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operators',type=Path,required=True)
    p.add_argument('--upper',required=True,help='JSON list of retained vibrational occupations')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--h31-pair',help='JSON pair of occupations')
    p.add_argument('--h31-only',action='store_true')
    p.add_argument('--wave-checkpoint',action='store_true',
        help='save thin first-order wave images for coordinate-gauge transport; no Q diagonalization')
    p.add_argument('--lower-J',type=int,default=0)
    p.add_argument('--upper-J',type=int,default=1)
    p.add_argument('--rotationless-reference',action='store_true',
        help='three Cartesian vector columns with zero angular operators; not a physical J=0 to 0 E1 line')
    a=p.parse_args();host=require_compute_host();
    if a.lower_J<0 or a.upper_J<0 or abs(a.upper_J-a.lower_J)>1 or a.lower_J+a.upper_J==0:
        raise ValueError('allowed E1 endpoint J values required')
    if a.rotationless_reference and (a.lower_J,a.upper_J)!=(0,1):
        raise ValueError('Cartesian vector reference must retain its J=0/1 storage dimensions')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    source=hashlib.sha256(a.operators.read_bytes()).hexdigest()
    if a.output.exists():
        saved=json.loads(a.output.read_text())
        if (saved['operator_sha256']!=source or
            (saved.get('lower_J',0),saved.get('upper_J',1))!=(a.lower_J,a.upper_J)):raise ValueError('completed result uses different operator source')
        print('RESUME',a.output,flush=True);return
    o,checks,corrections=load(a.operators);n=len(o.frequencies_cm);upper=tuple(map(tuple,json.loads(a.upper)))
    if len(upper)>4:
        raise ValueError('This frozen molecular campaign permits at most four upper vibrational parents')
    print('OPERATORS assembled',o.coordinate_kind,checks,flush=True)
    report=dict(host=host,operator_sha256=source,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),coordinate_kind=o.coordinate_kind,
        method='bare-normal Taylor contact through second order; retained polyad',
        upper_parents=upper,checks=checks,electronic_evaluations=0,lower_J=a.lower_J,upper_J=a.upper_J)
    if not a.h31_only:
        upper_j=(np.zeros((3,3,3)) if a.rotationless_reference else
                 np.array(angular_momentum_operators(a.upper_J)))
        phi=(np.eye(3).reshape(3,1,3) if a.rotationless_reference else
             body_fixed_direction_cosines(a.lower_J,a.upper_J))
        response=polyad_taylor_dipole_orders(o,[(0,)*n],upper,
            np.array(angular_momentum_operators(a.lower_J)),upper_j,
            phi,maximum_states=50000,maximum_bytes=16*1024**3,
            progress=lambda *items:print(*items,flush=True),**corrections)
        if a.wave_checkpoint:
            images=[]
            for wave,nr in zip(response.endpoint_waves,(2*a.lower_J+1,3 if a.rotationless_reference else 2*a.upper_J+1)):
                image=np.zeros((len(response.occupations)*nr,len(wave.selected)),complex)
                image[np.asarray(wave.external)]=wave.first
                images.append(image)
            np.savez_compressed(a.output.with_suffix('.waves.npz'),
                occupations=np.asarray(response.occupations),lower_first=images[0],upper_first=images[1],
                lower_rotation=response.endpoint_rotations[0],upper_rotation=response.endpoint_rotations[1],
                lower_selected=response.lower_selected,upper_selected=response.upper_selected)
        el,vl=eigh(sum(response.lower_hamiltonian_orders_cm));eu,vu=eigh(sum(response.upper_hamiltonian_orders_cm))
        moments=[vl.conj().T@m@vu for m in response.moment_orders]
        report.update(virtual_closure=len(response.occupations),external_first_mixing=response.first_mixing,
            external_second_mixing=response.second_mixing,
            lower_hamiltonian_orders_cm=[encoded(h) for h in response.lower_hamiltonian_orders_cm],
            upper_hamiltonian_orders_cm=[encoded(h) for h in response.upper_hamiltonian_orders_cm],
            upper_eigenvectors=encoded(vu),moment_orders_debye=[encoded(m) for m in moments],
            retained_moment_orders_debye=[encoded(m) for m in response.moment_orders],
            endpoint_rotations=[encoded(v) for v in response.endpoint_rotations],
            rotationless_vector_reference=bool(a.rotationless_reference),
            lower_eigenvectors=encoded(vl),lower_energies_cm=el.tolist(),upper_energies_cm=eu.tolist(),
            frequencies_cm=(eu-el[0]).tolist(),line_strengths_D2=abs(sum(moments)[0])**2,
            convention='polyad eigenlines from the order-two effective H; all property orders rotated by those same polyad vectors; no scalar isolated-band HW factor assigned to a mixed line')
        report['line_strengths_D2']=report['line_strengths_D2'].tolist()
        # Save completed amplitudes before any independent H31 diagnostic.
        a.output.with_suffix('.amplitudes.json').write_text(json.dumps(report,indent=2)+'\n')
        print('AMPLITUDES',a.output.with_suffix('.amplitudes.json'),len(response.occupations),flush=True)
    if a.h31_pair:
        states=tuple(map(tuple,json.loads(a.h31_pair)))
        contact=h31_contact_matrix(o,states,resonance_tolerance_cm=100.)
        report['H31']=dict(resonance_window_cm=100.,pair=states,
            **{name:encoded(value[:,0,1]) for name,value in contact.items()})
    a.output.write_text(json.dumps(report,indent=2)+'\n');print('COMPLETED',a.output,flush=True)


if __name__=='__main__':main()
