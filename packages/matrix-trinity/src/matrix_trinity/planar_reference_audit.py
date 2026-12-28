"""Independent checks of a purported planar excited-state minimum.

This checks the supplied state gradient and Hessian, not its filename or
the convergence of a different root in an earlier optimization. Cartesian
projection is an independent diagnostic; optimization remains in ESALC-I.
"""
import numpy as np
from scipy.linalg import null_space
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM


def qualify_planar_minimum(data, *, maximum_force_hartree_per_bohr):
    tolerance=float(maximum_force_hartree_per_bohr)
    xyz=np.asarray(data['coordinates_bohr'],float)
    mass=np.asarray(data['masses_amu'],float)
    gradient=np.asarray(data['gradient_hartree_per_bohr'],float).reshape(-1,3)
    hessian=np.asarray(data['hessian_hartree_per_bohr2'],float)
    n=len(mass)
    if (xyz.shape!=(n,3) or gradient.shape!=(n,3) or hessian.shape!=(3*n,3*n)
            or n<3 or np.any(mass<=0) or not np.isfinite(tolerance) or tolerance<=0
            or not all(np.isfinite(v).all() for v in (xyz,mass,gradient,hessian))):
        raise ValueError('complete finite planar-state fields and original force tolerance required')
    centered=xyz-np.average(xyz,axis=0,weights=mass)
    _,singular,axes=np.linalg.svd(centered*np.sqrt(mass[:,None]),full_matrices=False)
    if singular[1]<=64*np.finfo(float).eps*singular[0]:
        raise ValueError('a nonlinear planar molecular reference is required')
    plane=axes[:2].T;normal=axes[2]
    tangential=gradient@plane@plane.T
    maximum=float(np.max(abs(tangential)))
    # Remove the two in-plane translations and the rotation about the normal
    # from the complete in-plane mass-weighted Cartesian tangent space.
    embedding=np.kron(np.eye(n),plane)
    rigid=np.column_stack([np.tile(plane[:,k],n) for k in range(2)]+
                          [np.cross(np.tile(normal,(n,1)),centered).ravel()])
    root_mass=np.sqrt(np.repeat(mass,3))
    tangent=embedding@null_space((embedding.T@(root_mass[:,None]*rigid)).T)
    if tangent.shape[1]!=2*n-3:
        raise ValueError('planar vibrational rank differs from 2N-3')
    field=(hessian/root_mass[:,None])/root_mass[None,:]
    curvature=tangent.T@field@tangent
    eigen=np.linalg.eigvalsh((curvature+curvature.T)/2)
    frequencies=np.sign(eigen)*np.sqrt(abs(eigen))*HESSIAN_EIGENVALUE_TO_CM
    stable=bool(np.all(eigen>0))
    return dict(status='PASS' if maximum<=tolerance and stable else 'PLANAR_MINIMUM_NOT_QUALIFIED',
        maximum_in_plane_force_hartree_per_bohr=maximum,
        maximum_force_tolerance_hartree_per_bohr=tolerance,
        maximum_normal_force_hartree_per_bohr=float(np.max(abs(gradient@normal))),
        maximum_distance_from_best_plane_bohr=float(np.max(abs(centered@normal))),
        in_plane_vibrational_frequencies_cm=frequencies.tolist(),planar_vibrational_rank=len(eigen),
        in_plane_Hessian_positive=stable,
        target_state=None if data.get('electronic') is None else data['electronic']['target_state'],
        state_identity_inferred=False,
        scope='supplied-state planar stationarity and index only; electronic identity requires its own overlap evidence')


def run_planar_reference_audit(request):
    import hashlib
    from pathlib import Path
    from .vibronic_gaussian import read_gaussian_vibronic_data
    if request.get('schema')!='matrix.sati.planar_reference_audit_request.v1':
        raise ValueError('identified planar reference audit request required')
    source=Path(request['source_fchk'])
    if hashlib.sha256(source.read_bytes()).hexdigest()!=request['source_fchk_sha256']:
        raise ValueError('planar source field fingerprint differs')
    data=read_gaussian_vibronic_data(source)
    if 'field_npz' in request:
        field=Path(request['field_npz'])
        if hashlib.sha256(field.read_bytes()).hexdigest()!=request['field_sha256']:
            raise ValueError('final planar field fingerprint differs')
        with np.load(field,allow_pickle=False) as archive:
            if not np.array_equal(archive['atomic_numbers'],data['atomic_numbers']):
                raise ValueError('final planar field atom order differs')
            data.update(coordinates_bohr=archive['coordinates_angstrom']/.529177210903,
                        gradient_hartree_per_bohr=archive['gradient_hartree_per_bohr'],
                        hessian_hartree_per_bohr2=archive['hessian_hartree_per_bohr2'])
    result=qualify_planar_minimum(data,maximum_force_hartree_per_bohr=request['maximum_force_hartree_per_bohr'])
    return dict(result,schema='matrix.sati.planar_reference_audit_result.v1',
                source_fchk_sha256=request['source_fchk_sha256'],field_sha256=request.get('field_sha256'),
                new_electronic_jobs=0)
