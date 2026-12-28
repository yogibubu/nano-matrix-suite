"""Stationary rigid-fragment basins for capture-surface enclosure.

Only an already qualified scalar field is evaluated. Fragment membership,
symmetry and the radial domain are supplied by the established binding.
Exact rigid rotations preserve the intrafragment geometry in searches and
curvature checks; a Cartesian linear displacement is not used as a Hessian
chart for constrained rigid fragments.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


class CaptureBasinCore:
    """Invariant cores around certified minima, for first-passage fate tracking.

    Every interfragment nuclear distance must lie within the supplied width of
    one reference; the energy must retain the specified fraction of that
    reference's binding. Core geometry and escaped-reactant boundaries are
    separately controlled. An entered complex is a capture state, not products.
    """

    def __init__(self, geometries_angstrom, energies_hartree, fragments):
        x = np.asarray(geometries_angstrom, float)
        e = np.asarray(energies_hartree, float)
        groups = tuple(np.asarray(g, int) for g in fragments)
        if (x.ndim != 3 or x.shape[-1] != 3 or not len(x)
                or e.shape != (len(x),) or not np.isfinite(x).all()
                or not np.isfinite(e).all() or np.any(e >= 0)
                or len(groups) != 2 or any(not len(g) for g in groups)
                or sorted(np.concatenate(groups).tolist()) != list(range(x.shape[1]))):
            raise ValueError('negative certified references and a complete fragment partition required')
        self.fragments = groups
        self.energies_hartree = e.copy()
        self.signatures = np.array([self.observation(y, v)[1:] for y, v in zip(x, e)])

    def observation(self, xyz_angstrom, energy_hartree):
        x = np.asarray(xyz_angstrom, float)
        a, b = self.fragments
        distances = np.linalg.norm(x[a, None]-x[None, b], axis=-1).ravel()
        result = np.r_[energy_hartree, distances]
        if not np.isfinite(result).all():
            raise ValueError('finite basin observation required')
        return result

    def classify(self, observation, *, width_angstrom, binding_fraction, escape_angstrom):
        if not (width_angstrom > 0 and 0 < binding_fraction < 1 and escape_angstrom > 0):
            raise ValueError('positive core/escape distances and a binding fraction in (0,1) required')
        v = np.asarray(observation, float)
        if v.shape != (self.signatures.shape[1]+1,) or not np.isfinite(v).all():
            raise ValueError('compatible finite invariant basin observation required')
        close = np.max(abs(self.signatures-v[None, 1:]), axis=1) <= width_angstrom
        core = close & (v[0] <= binding_fraction*self.energies_hartree)
        escaped = np.min(v[1:]) >= escape_angstrom
        if escaped and np.any(core):
            raise ValueError('complex cores and escaped-reactant region overlap')
        if np.any(core):
            return 'complex_basin', 'complex_core'
        if escaped:
            return None, 'reactants'
        return ('complex_neighborhood' if np.any(close) else None), None


def discover_rigid_capture_basins(binding, field, references, *, qualification, radius_min,
        radius_max, translation_bound=1.5, rotation_bound=np.pi/2,
        maximum_iterations=150, gradient_tolerance=1.e-6,
        curvature_tolerance=1.e-7, deduplication_angstrom=.02, workers=1):
    """Certify attractive stationary basins from every supplied reference.

    A returned minimum requires a small actual gradient, no radial/search-box
    boundary, and a nonnegative Hessian with the physical rigid rank. Search
    failures remain in the report. This finite census does not prove absence
    of additional basins outside its starting set or qualified domain.
    """
    from matrix_smith.fragment_response import relative_rigid_fragment_tangent_frames
    if (qualification.get('physical_field_qualified') is not True
            or qualification.get('potential_id')!=field.potential_id
            or qualification.get('implementation_id')!=field.implementation_id
            or not qualification.get('conditions')
            or not all(v is True for v in qualification['conditions'].values())):
        raise ValueError('matching complete-field qualification required before basin discovery')
    x=np.asarray(references,float)
    groups=tuple(np.asarray(v,int)-1 for v in binding.fragment_atoms)
    if (x.ndim!=3 or not len(x) or x.shape[-1]!=3 or len(groups)!=2
            or not np.isfinite(x).all() or not 0<radius_min<radius_max
            or min(translation_bound,rotation_bound,gradient_tolerance,
                   curvature_tolerance,deduplication_angstrom)<=0
            or maximum_iterations<1 or workers<1):
        raise ValueError('finite complete fragment references and positive finite search controls required')
    moving=groups[1]
    dimension=relative_rigid_fragment_tangent_frames(x[:1],groups).shape[1]
    lower=np.r_[[-translation_bound]*3,[-rotation_bound]*3]
    upper=-lower
    energies=np.asarray(field(x))
    scores=np.asarray(binding.domain_scores_cartesian(x))
    starts=np.flatnonzero((energies<0)&(scores.min(1)>=radius_min-1e-9)
                         &(scores.min(1)<=radius_max))

    def one(index):
        reference=x[index];center=reference[moving].mean(0)
        def geometries(q):
            q=np.atleast_2d(q);v=np.repeat(reference[None],len(q),axis=0)
            rotation=Rotation.from_rotvec(q[:,3:]).as_matrix()
            v[:,moving]=np.einsum('nij,aj->nai',rotation,reference[moving]-center)+center+q[:,:3,None].transpose(0,2,1)
            return v
        def values(q):
            v=geometries(q);radii=np.asarray(binding.domain_scores_cartesian(v))
            valid=(radii.min(1)>=radius_min)&(radii.min(1)<=radius_max)
            result=.1+np.sum(np.maximum(radius_min-radii,0)**2,axis=1)
            result+=np.maximum(radii.min(1)-radius_max,0)**2
            if valid.any():result[valid]=field(v[valid])
            return result
        def objective(q):
            h=1e-5;qs=np.vstack((q,q+h*np.eye(6),q-h*np.eye(6)));e=values(qs)
            return float(e[0]),(e[1:7]-e[7:])/(2*h)
        fit=minimize(objective,np.zeros(6),jac=True,method='L-BFGS-B',
            bounds=list(zip(lower,upper)),options=dict(maxiter=maximum_iterations,
                gtol=gradient_tolerance*.1,ftol=1e-14,maxls=30))
        energy,g=objective(fit.x);geometry=geometries(fit.x)[0]
        radii=np.asarray(binding.domain_scores_cartesian(geometry[None]))[0]
        boundary=(np.min(np.minimum(fit.x-lower,upper-fit.x))<1e-5
                  or radii.min()<radius_min+.005 or radii.min()>radius_max-.005)
        # Remove exact parameter redundancies (e.g. rotation about a linear
        # fragment axis) before measuring physical curvatures.
        eps=1e-5
        derivative=(geometries(fit.x+eps*np.eye(6))-geometries(fit.x-eps*np.eye(6))).reshape(6,-1)/(2*eps)
        axes,singular,_=np.linalg.svd(derivative,full_matrices=False)
        rank=int(np.sum(singular>singular[0]*1e-9));projection=axes[:,:rank].T
        h=1e-4;H=np.zeros((rank,rank));basis=projection*h
        diag=values(np.vstack((fit.x+basis,fit.x-basis)))
        H[np.diag_indices(rank)]=(diag[:rank]+diag[rank:]-2*energy)/h**2
        for a in range(rank):
            for b in range(a):
                v=values(np.array([fit.x+basis[a]+basis[b],fit.x+basis[a]-basis[b],
                                  fit.x-basis[a]+basis[b],fit.x-basis[a]-basis[b]]))
                H[a,b]=H[b,a]=(v[0]-v[1]-v[2]+v[3])/(4*h*h)
        spectrum=np.linalg.eigvalsh(H)
        stationary=float(abs(g).max())<=gradient_tolerance
        stable=(spectrum.min()>=-curvature_tolerance
                and np.count_nonzero(spectrum>curvature_tolerance)>=dimension)
        accepted=energy<0 and stationary and stable and not boundary
        return dict(reference_index=int(index),energy_hartree=energy,
            gradient_max=float(abs(g).max()),hessian_eigenvalues=spectrum.tolist(),
            physical_rigid_dimension=int(dimension),curvature_chart_rank=rank,
            curvature_step=h,boundary=bool(boundary),
            optimizer_success=bool(fit.success),stationary=bool(stationary),
            stable=bool(stable),accepted=bool(accepted),
            contact_distances_angstrom=radii.tolist(),geometry_angstrom=geometry.tolist())
    if workers==1:
        rows=list(map(one,starts))
    else:
        from joblib import Parallel,delayed
        rows=Parallel(n_jobs=workers,backend='loky')(delayed(one)(int(i))for i in starts)
    unique=[];signatures=[]
    for row in sorted((v for v in rows if v['accepted']),key=lambda v:v['energy_hartree']):
        geometry=np.array(row['geometry_angstrom'])
        signature=np.linalg.norm(geometry[groups[0],None]-geometry[None,groups[1]],axis=2).ravel()
        if any(np.sqrt(np.mean((signature-v)**2))<deduplication_angstrom for v in signatures):continue
        unique.append(row);signatures.append(signature)
    return dict(schema='matrix.vrc.rigid_capture_basin_census.v1',
        potential_id=field.potential_id,qualified_radial_domain_angstrom=[radius_min,radius_max],
        input_references=len(x),searches=len(rows),accepted_searches=sum(v['accepted']for v in rows),
        basin_count=len(unique),basins=unique,rows=rows,new_electronic_jobs=0)
