"""Read documented CFOUR FILE15/20/24, preserving full Cartesian derivatives.

When coordinates are absent from an archive, the equilibrium Cartesian
geometry is recovered from rotational covariance of F2/F3, not fitted to
spectroscopy. F4 supplies an independent rotational-covariance check.
"""
from pathlib import Path
from itertools import permutations
import argparse,hashlib,json,platform
import numpy as np


def read_tensor(path,degree):
    from math import comb
    tokens=path.read_text().split();nat=int(tokens[0]);dim=nat*3
    values=np.array([float(t.replace('D','E')) for t in tokens[2:]])
    if degree==2:
        if values.size!=dim**2:raise ValueError('full Cartesian FILE15 matrix required')
        result=values.reshape(dim,dim)
        if not np.allclose(result,result.T,atol=1e-10):raise ValueError('FILE15 is not symmetric')
        return result
    if values.size!=comb(dim+degree-1,degree):raise ValueError('packed Cartesian derivative count disagrees')
    def ordered(d,upper):
        if d==0:yield ();return
        for i in range(upper):
            for rest in ordered(d-1,i+1):yield (i,)+rest
    result=np.zeros((dim,)*degree)
    for key,value in zip(ordered(degree,dim),values):
        for perm in set(permutations(key)):result[perm]=value
    return result


def reconstruct_equilibrium_geometry(F2,F3,masses):
    n=len(masses);operators=[];matrices=[];targets=[]
    for axis in np.eye(3):
        A=np.column_stack([np.cross(axis,e) for e in np.eye(3)])
        R=np.kron(np.eye(n),A);operators.append(R)
        matrices.append(np.einsum('ijk,kl->ijl',F3,R).reshape(-1,3*n))
        targets.append((R@F2-F2@R).ravel())
    com=np.zeros((3,3*n))
    for i,m in enumerate(masses):com[:,3*i:3*i+3]=np.eye(3)*m/sum(masses)
    matrix=np.concatenate(matrices+[com]);target=np.concatenate(targets+[np.zeros(3)])
    x,_,rank,_=np.linalg.lstsq(matrix,target,rcond=None)
    if rank!=3*n:raise ValueError('rotational covariance does not determine a unique centered geometry')
    residual=np.linalg.norm(matrix@x-target)/np.linalg.norm(target)
    if residual>1e-5:raise ValueError('F2/F3 are not a consistent stationary Cartesian field')
    harmonic_rot=max(np.linalg.norm(F2@R@x)/max(np.linalg.norm(F2)*np.linalg.norm(x),1e-30) for R in operators)
    return x.reshape(n,3),operators,dict(cubic_covariance_relative_residual=float(residual),
        harmonic_rotational_relative_residual=float(harmonic_rot),coordinate_source='rotational covariance of published F2/F3; center of mass fixed at zero')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--atoms',nargs='+',required=True);p.add_argument('--masses',type=float,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    paths=[a.directory/name for name in ('file15.txt','file20.txt','file24.txt')]
    F2,F3,F4=[read_tensor(path,degree) for path,degree in zip(paths,(2,3,4))]
    if len(a.masses)!=len(a.atoms) or F2.shape!=(3*len(a.atoms),)*2:raise ValueError('atom ordering/mass dimensions disagree')
    xyz,rotations,report=reconstruct_equilibrium_geometry(F2,F3,np.array(a.masses))
    quartic=[]
    for R in rotations:
        lhs=np.einsum('ijkl,l->ijk',F4,R@xyz.ravel())
        rhs=np.einsum('ia,ajk->ijk',R,F3)+np.einsum('ja,iak->ijk',R,F3)+np.einsum('ka,ija->ijk',R,F3)
        quartic.append(float(np.linalg.norm(lhs-rhs)/max(np.linalg.norm(rhs),1e-30)))
    report['quartic_covariance_relative_residual']=quartic
    if max(quartic)>1e-4:raise ValueError('independent F4 rotational covariance check failed')
    report['source_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    report['host']=platform.node();report['units']='Cartesian Hartree / bohr^degree; geometry bohr'
    a.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output/'cartesian_qff.npz',F2=F2,F3=F3,F4=F4,coordinates_bohr=xyz)
    (a.output/'geometry.xyz').write_text(str(len(a.atoms))+'\ngeometry recovered from rotational covariance\n'+''.join(
        f'{atom} {x*.529177210903:.12f} {y*.529177210903:.12f} {z*.529177210903:.12f}\n' for atom,(x,y,z) in zip(a.atoms,xyz)))
    (a.output/'provenance.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
