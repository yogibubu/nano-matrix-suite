"""Prepare a declared rigid-fragment coaxial water rotor as a LOCK control.

The geometry and Fourier coefficients are explicit model inputs. This is a
phenomenological operator check, not an electronic PES fit or an SE result.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    req=json.loads(args.request.read_text());out=args.output;out.mkdir(parents=True,exist_ok=True)
    xyz=np.array(req['reference_geometry_A']);donor,hydrogen,oxygen,h1,h2=np.array(req['atoms_one_based'])-1
    axis=xyz[hydrogen]-xyz[donor];axis/=np.linalg.norm(axis)
    normal=np.array(req['fragment_plane_normal']);normal-=normal@axis*axis;normal/=np.linalg.norm(normal)
    across=np.cross(normal,axis)
    phi=np.linspace(-np.pi,np.pi,257)
    distance=np.full(len(phi),req['distance_cosine_coefficients_A'][0])
    for k,c in enumerate(req['distance_cosine_coefficients_A'][1:],1):distance+=c*np.cos(2*k*phi)
    x=np.broadcast_to(xyz,(len(phi),*xyz.shape)).copy()
    x[:,oxygen]=xyz[hydrogen]+distance[:,None]*axis
    theta=np.radians(req['water_angle_deg'])/2;bond=req['water_OH_A']
    direction=np.cos(phi)[:,None]*across+np.sin(phi)[:,None]*normal
    for h,sign in ((h1,1),(h2,-1)):
        x[:,h]=x[:,oxygen]+bond*(np.cos(theta)*axis+sign*np.sin(theta)*direction)
    permutation=np.arange(len(xyz));permutation[[h1,h2]]=permutation[[h2,h1]]
    error=float(abs(x[128:]-x[:129,permutation]).max())
    np.savez_compressed(out/'torsion_path.npz',phi_rad=phi,coordinates_A=x)
    audit=dict(hydrogen_exchange_closure_A=error,source='Declared analytic coaxial model',new_QM=0)
    (out/'torsion_path_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    fit=dict(coefficients_cm1=req['potential_coefficients_cm1'],source=req['source'],
        interpretation='Published phenomenological potential and flexible distance, not a new ab initio fit',
        request_sha256=hashlib.sha256(args.request.read_bytes()).hexdigest(),new_QM=0)
    (out/'torsion_potential_fit.json').write_text(json.dumps(fit,indent=2)+'\n')
    print(json.dumps(audit))


if __name__=='__main__':main()
