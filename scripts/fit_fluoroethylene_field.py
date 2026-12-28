"""Fit the acquired two-step VPT2 model with explicit source coverage.

Unknown all-distinct quartics/cubic dipole derivatives remain marked unknown.
Their zero completion defines the finite comparison model, not a measured
statement about the electronic PES/DMS. Actual residual forces are retained.
"""
from pathlib import Path
from itertools import permutations,combinations_with_replacement
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_acquire import reference,aligned_point,EH
from fluoroethylene_field import SparsePolynomial


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--labels',nargs='+',default=['coarse','fine'])
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve();ref=reference(root)
    x=np.array(ref['reference_xyz_bohr']);t=np.array(ref['tangent_bohr']);char=np.array(ref['mode_reflection_characters'])
    center=aligned_point(root/'vinyl_freq.fchk',x,t)
    steps=dict(coarse=.16,fine=.08);summary=dict(host=host,reference_sha256=ref['fchk_sha256'],fields={})
    for label in a.labels:
        step=steps[label];points=[]
        for k in range(12):
            pair=[]
            for sign in (-1,1):
                name=f'{label}_q{k:02d}_'+('m' if sign<0 else 'p')
                path=root/(name+'.fchk');log=root/(name+'.log')
                if not path.exists() or not log.exists() or 'Normal termination' not in log.read_text(errors='replace')[-4000:]:
                    raise SystemExit('completed derivative point not yet available: '+name)
                q=np.zeros(12);q[k]=sign*step
                value=aligned_point(path,x+np.einsum('aik,k->ai',t,q),t)
                value['name']=name;value['q']=q.tolist();pair.append(value)
            points.append(pair)
        f1=np.array(center['gradient_cm']);f2=np.array(center['hessian_cm']);f3=np.empty((12,12,12))
        d0=np.array(center['dipole_debye']);d1=np.array(center['dipole_jacobian_debye'])
        d2=np.empty((3,12,12));f4=np.zeros((12,)*4);d3=np.zeros((3,12,12,12))
        f4count=np.zeros_like(f4,int);d3coverage=np.zeros((12,)*3,bool)
        f4estimates={}
        for k,(minus,plus) in enumerate(points):
            hm,hp=np.array(minus['hessian_cm']),np.array(plus['hessian_cm'])
            jm,jp=np.array(minus['dipole_jacobian_debye']),np.array(plus['dipole_jacobian_debye'])
            f3[:,:,k]=(hp-hm)/(2*step);d2[:,:,k]=(jp-jm)/(2*step)
            fourth=(hp+hm-2*f2)/step**2
            third=(jp+jm-2*d1)/step**2
            for i in range(12):
                for j in range(12):
                    ids=tuple(sorted((i,j,k,k)));f4estimates.setdefault(ids,[]).append(fourth[i,j])
                for ids in set(permutations((i,k,k))):
                    d3[(slice(None),*ids)]=third[:,i];d3coverage[ids]=True
        f3=sum(f3.transpose(order) for order in permutations(range(3)))/6
        d2=(d2+d2.swapaxes(1,2))/2
        for ids,values in f4estimates.items():
            for perm in set(permutations(ids)):f4[perm]=np.mean(values);f4count[perm]=len(values)
        characters=[np.prod(char[list(ids)]) for ids in combinations_with_replacement(range(12),4)]
        missing4=int(sum(character==1 and len(set(ids))==4 for ids,character in zip(combinations_with_replacement(range(12),4),characters)))
        polar=np.array([1,1,-1])
        forbidden={}
        for name,array,rank,vector in [('F1',f1,1,False),('F2',f2,2,False),('F3',f3,3,False),('F4',f4,4,False),
            ('D0',d0,0,True),('D1',d1,1,True),('D2',d2,2,True),('D3',d3,3,True)]:
            mask=np.ones((12,)*rank,int)
            for axis in range(rank):
                shape=[1]*rank;shape[axis]=12;mask=mask*char.reshape(shape)
            allowed=mask==1 if not vector else polar.reshape((3,)+(1,)*rank)*mask==1
            forbidden[name]=float(np.max(abs(array[~allowed]),initial=0));array[~allowed]=0
        field=dict(force1_cm=f1,force2_cm=f2,force3_cm=f3,force4_cm=f4,
            force4_coverage=f4count>0,dipole0_debye=d0,dipole1_debye=d1,dipole2_debye=d2,dipole3_debye=d3,
            dipole3_coverage=d3coverage)
        np.savez_compressed(root/f'field_{label}.npz',**field)
        v=SparsePolynomial([np.array(0.),f1,f2,f3,f4]);dip=SparsePolynomial([d0,d1,d2,d3])
        residuals=[]
        for pair in points:
            for point in pair:
                q=np.array(point['q'])
                hp=f2+np.einsum('ijk,k->ij',f3,q)+.5*np.einsum('ijkl,k,l->ij',f4,q,q)
                gp=f1+f2@q+.5*np.einsum('ijk,j,k->i',f3,q,q)+np.einsum('ijkl,j,k,l->i',f4,q,q,q)/6
                jp=d1+np.einsum('aij,j->ai',d2,q)+.5*np.einsum('aijk,j,k->ai',d3,q,q)
                residuals.append(dict(name=point['name'],energy_cm=float(v(q)[0]-(point['energy_hartree']-center['energy_hartree'])*EH),
                    gradient_cm=float(np.max(abs(gp-np.array(point['gradient_cm'])))),
                    hessian_cm=float(np.max(abs(hp-np.array(point['hessian_cm'])))),
                    dipole_D=float(np.max(abs(dip(q)[0]-np.array(point['dipole_debye'])))),
                    dipole_jacobian_D=float(np.max(abs(jp-np.array(point['dipole_jacobian_debye']))))))
        record=dict(step_dimensionless=step,source_points=25,field_sha256=hashlib.sha256((root/f'field_{label}.npz').read_bytes()).hexdigest(),
            omitted_symmetry_allowed_all_distinct_quartics=missing4,
            coverage='full F3; semidiagonal F4; full D2; semidiagonal D3',
            completion_policy='vpt2-semidiagonal-zero-completion.v1; unknown terms are not measured zero',
            residual_force_retained=True,symmetry_forbidden_residuals=forbidden,point_residuals=residuals,
            source_fchk_sha256={point['name']:point['fchk_sha256'] for pair in points for point in pair})
        summary['fields'][label]=record
        print('FIT',label,'max residuals',{key:max(abs(r[key]) for r in residuals) for key in ['energy_cm','gradient_cm','hessian_cm','dipole_D','dipole_jacobian_D']},flush=True)
    (root/'field_fit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('FITS COMPLETE; held-out validation and geometry qualification still required',flush=True)


if __name__=='__main__':main()
