"""Value-geometry qualification of a proposed clamped angular reflection."""
import hashlib
import json
import numpy as np


def qualify_reflected_path(reference_angstrom,masses,coordinate_covector,amplitudes,
        rotation,permutation,*,tolerance_angstrom=1e-8):
    """Qualify Q -> -Q using an ORACLE molecular reflection, without QM."""
    x=np.asarray(reference_angstrom,float);m=np.asarray(masses,float)
    r=np.asarray(rotation,float);p=np.asarray(permutation,int)
    row=np.asarray(coordinate_covector,float).reshape(x.shape);q=np.asarray(amplitudes,float)
    if (r.shape!=(3,3) or sorted(p.tolist())!=list(range(len(x)))
            or not np.array_equal(m[p],m) or not np.array_equal(p[p],np.arange(len(x)))
            or not np.allclose(r.T@r,np.eye(3),atol=1e-10)
            or not np.allclose(r@r,np.eye(3),atol=1e-10) or not np.isclose(np.linalg.det(r),-1.,atol=1e-10)):
        raise ValueError('mass-preserving involutive molecular reflection required')
    reflected=x[p]@r.T
    error=float(np.max(abs(reflected-x)))
    if error>tolerance_angstrom:raise ValueError('molecular reference is not invariant under the supplied reflection')
    reflected_row=np.empty_like(row);reflected_row[p]=row@r
    residual=float(np.linalg.norm(reflected_row+row)/max(np.linalg.norm(row),1e-30))
    if residual>1e-8:raise ValueError('the promoted coordinate is not odd under the molecular reflection')
    pairs={}
    for i,value in enumerate(q):
        j=int(np.argmin(abs(q+value)))
        if abs(q[j]+value)>1e-10:raise ValueError('approved amplitudes do not form reflection pairs')
        if value<0:pairs[str(i)]=j
    return dict(status='PASS',rotation=r.tolist(),permutation=p.tolist(),
        reference_error_angstrom=error,coordinate_oddness_residual=residual,
        independent_indices=np.flatnonzero(q>=0).tolist(),dependent_pairs=pairs,
        independent_count=int(np.count_nonzero(q>=0)),full_amplitude_count=len(q),new_QM=0)


def reflect_cartesian_vibronic_operators(*,rotation,electronic_parities,initial_parity,
        potential_cm=None,transition_dipoles=None,nac_cartesian=None,atom_permutation=None):
    """Reflect operators in a declared electronic gauge; never infer phases.

    Scalar electronic matrix elements carry the product of state parities.
    Polar vectors additionally transform in Cartesian space. A derivative
    coupling bank also follows the declared atom permutation.
    """
    r=np.asarray(rotation,float);s=np.asarray(electronic_parities,float)
    if r.shape!=(3,3) or not np.allclose(r.T@r,np.eye(3),atol=1e-10) or np.any(abs(s)!=1) or initial_parity not in (-1,1):
        raise ValueError('orthogonal spatial operation and explicit electronic parities required')
    result={}
    if potential_cm is not None:
        h=np.asarray(potential_cm)
        if h.shape!=(len(s),len(s)):raise ValueError('electronic potential shape mismatch')
        result['potential_cm']=s[:,None]*h*s[None,:]
    if transition_dipoles is not None:
        mu=np.asarray(transition_dipoles)
        if mu.shape!=(len(s),3):raise ValueError('transition dipole shape mismatch')
        result['transition_dipoles']=initial_parity*s[:,None]*(mu@r.T)
    if nac_cartesian is not None:
        d=np.asarray(nac_cartesian);p=np.asarray(atom_permutation,int)
        if d.ndim!=4 or d.shape[:2]!=(len(s),len(s)) or d.shape[-1]!=3 or sorted(p.tolist())!=list(range(d.shape[2])):
            raise ValueError('atom-ordered electronic derivative coupling bank required')
        result['nac_cartesian']=s[:,None,None,None]*s[None,:,None,None]*(d[:,:,p,:]@r.T)
    return result


def audit_clamped_reflection(tree, reference_values, active_indices, points,
                            masses, plane_normal, *, atom_permutations,
                            tolerance_angstrom=1e-7):
    """Check closure of the actual frozen family, including atom labels.

    The proposed operation negates the absolute active dihedrals. Remaining
    coordinates stay frozen. Physical Cartesian reflection and allowed atom
    permutations are evaluated independently of the periodic fitting basis.
    Proper SVD alignment is used for values only, never differentiated.
    """
    ref=np.asarray(reference_values,float);active=np.asarray(active_indices,int)
    points=np.asarray(points,float);m=np.asarray(masses,float)
    normal=np.asarray(plane_normal,float);normal=normal/np.linalg.norm(normal)
    permutations=tuple(tuple(map(int,p)) for p in atom_permutations)
    if (points.ndim!=2 or not len(points) or points.shape[1]!=len(active) or np.any(m<=0)
            or not permutations or any(sorted(p)!=list(range(len(m))) for p in permutations)
            or any(not np.array_equal(m[list(p)],m) for p in permutations)
            or not np.isfinite(points).all() or not np.isfinite(tolerance_angstrom) or not tolerance_angstrom>0):
        raise ValueError('Finite source points, mass-preserving permutations and positive tolerance required')
    rows=[]
    for point in points:
        natural=ref.copy();natural[active]+=point;x=tree.geometry(natural)
        mirror=x-2*(x@normal)[:,None]*normal
        reflected=ref.copy();reflected[active]=-natural[active];target=tree.geometry(reflected)
        target-=np.average(target,axis=0,weights=m);best=None
        for permutation in permutations:
            y=mirror[list(permutation)].copy();y-=np.average(y,axis=0,weights=m)
            u,_,vh=np.linalg.svd((y*m[:,None]).T@target)
            rotation=u@np.diag([1.,1.,np.linalg.det(u@vh)])@vh
            delta=y@rotation-target;rms=float(np.sqrt(np.sum(m[:,None]*delta**2)/(3*m.sum())))
            if best is None or rms<best['mass_weighted_RMS_A']:
                best=dict(mass_weighted_RMS_A=rms,maximum_atom_error_A=float(np.linalg.norm(delta,axis=1).max()),
                          atom_permutation=list(permutation))
        rows.append(best)
    request=dict(reference_values=ref.tolist(),active_indices=active.tolist(),points=points.tolist(),
                 masses_amu=m.tolist(),plane_normal=normal.tolist(),atom_permutations=permutations,
                 tolerance_angstrom=tolerance_angstrom)
    return dict(schema='matrix.dvr.clamped_reflection_geometry_audit.v1',
                passed=all(row['maximum_atom_error_A']<=tolerance_angstrom for row in rows),
                request_sha256=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest(),
                maximum_atom_error_A=max(row['maximum_atom_error_A'] for row in rows),rows=rows,
                experimental_data_used=False,new_QM=0)
