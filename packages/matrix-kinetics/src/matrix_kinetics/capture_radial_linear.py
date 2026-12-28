"""Radial-first exp/4/6 pair fit using the native positive-amplitude solve.

Radial observations fix one common repulsive exponent. At that frozen
exponent, intermediate configurations determine grouped linear amplitudes.
Charge sites and the variational Gaussian response remain explicitly fixed.
"""
import numpy as np
from scipy.optimize import lsq_linear,minimize_scalar
from matrix_engines.capture_radial_forms import exp46_features,gaussian_power_exp_features
from matrix_engines.exppe_gaussian import ExpPEGaussianModel,BOHR_ANGSTROM
from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
from matrix_engines.virtual_sites import mapped_site_jacobian


def pair_radial_design(mapped,xyz,frames,exponent,reference=None,*,form="exp-4-6",beta=.5,repulsion_scale=1.):
    if reference is None:
        if form=="exp-4-6":reference=3.
        else:raise ValueError("explicit qualified vdW references required")
    augmented,jac=mapped_site_jacobian(xyz,mapped.recipes)
    weights=mapped.model.radial_site_weights
    if weights is None:weights=np.eye(augmented.shape[1])
    centers=weights[None]@augmented
    relative=np.einsum('nka,nva->nkv',frames,jac).reshape(len(xyz),frames.shape[1],len(mapped.model.atoms),3)
    relative=np.einsum('sv,nkvc->nksc',weights,relative)*BOHR_ANGSTROM
    i,j,group=mapped.model.exppe_pairs.T
    delta=centers[:,i]-centers[:,j];r=np.linalg.norm(delta,axis=2)
    dr=np.einsum('npd,nkpd->nkp',delta/r[:,:,None],relative[:,:,i]-relative[:,:,j])
    if form=='exp-4-6':value,derivative=exp46_features(r.ravel(),exponent,reference)
    elif form=='exp-gaussian-powers':
        references=np.broadcast_to(np.asarray(reference,float),(len(mapped.model.epsilon_hartree),))
        pair_references=np.broadcast_to(references[group],r.shape)
        value,derivative=gaussian_power_exp_features(r.ravel(),exponent,pair_references.ravel(),beta,repulsion_scale)
    else:raise ValueError('unsupported radial design form')
    nterms=value.shape[-1]
    value=value.reshape(len(xyz),len(i),nterms);derivative=derivative.reshape(value.shape)
    ng=len(mapped.model.epsilon_hartree)
    design=np.zeros((len(xyz),1+frames.shape[1],nterms*ng))
    for pair,g in enumerate(group):
        design[:,0,nterms*g:nterms*(g+1)]+=value[:,pair]
        design[:,1:,nterms*g:nterms*(g+1)]+=dr[:,:,pair,None]*derivative[:,None,pair]
    return design


def fit_radial_then_intermediate(mapped,xyz,frames,observations,*,radial_indices,source_roles,checkpoint=None,resume=None):
    x,f,y=map(lambda a:np.asarray(a,float),(xyz,frames,observations))
    radial=np.asarray(radial_indices,int)
    if (len(source_roles)!=len(x) or any(r!='qm_training' for r in source_roles)
            or x.ndim!=3 or y.shape!=(len(x),1+f.shape[1]) or len(radial)<4
            or len(np.unique(radial))!=len(radial) or np.any(radial<0) or np.any(radial>=len(x))):
        raise ValueError('QM training data and unique retained radial indices required')
    record=mapped.model.to_dict();record['epsilon_hartree']=[0.]*len(record['epsilon_hartree'])
    electrostatic=MappedExpPEGaussianModel(mapped.atoms,mapped.recipes,ExpPEGaussianModel.from_dict(record))
    e,g,_,_=electrostatic.evaluate_arrays(x)
    mean=np.column_stack((e,np.einsum('nka,na->nk',f,g.reshape(len(x),-1))))
    target=y-mean;ng=len(mapped.model.epsilon_hartree);history=[]
    def solve(design,targets,prior=None):
        a=design.reshape(-1,3*ng)/1.e-4/np.sqrt(len(design));rhs=targets.ravel()/1.e-4/np.sqrt(len(design))
        scale=np.maximum(np.linalg.norm(a,axis=0),1.e-30)
        normalized=a/scale
        initial=np.zeros(3*ng) if prior is None else prior*scale
        matrix=np.vstack((normalized,.01*np.eye(3*ng)));values=np.r_[rhs,.01*initial]
        result=lsq_linear(matrix,values,bounds=(0,np.inf),tol=1.e-13,max_iter=1000)
        coefficients=result.x/scale
        return coefficients,dict(cost=float(np.sum((matrix@result.x-values)**2)),
            data_cost=float(np.sum((a@coefficients-rhs)**2)),iterations=int(result.nit),
            optimality=float(result.optimality),converged=bool(result.success),
            status=int(result.status),message=result.message)
    def radial_fit(b):
        design=pair_radial_design(mapped,x[radial],f[radial],b)
        coefficients,report=solve(design,target[radial])
        return coefficients,report
    grid=np.geomspace(.05,20.,129)
    saved={} if resume is None else {float(row['exponent']):row for row in resume.get('candidates',[])}
    for b in grid:
        if float(b) in saved:history.append(saved[float(b)])
        else:
            _,report=radial_fit(float(b));history.append(dict(exponent=float(b),**report))
        if checkpoint is not None:checkpoint(dict(stage='radial_exponent_grid',candidates=history))
    admissible=[i for i,row in enumerate(history) if row['converged']]
    if not admissible:raise RuntimeError('no converged radial amplitude candidate; checkpoint retained')
    k=min(admissible,key=lambda i:history[i]['cost'])
    def scalar_objective(b):
        _,report=radial_fit(float(b))
        return report['cost'] if report['converged'] else np.inf
    scalar=minimize_scalar(scalar_objective,
        bounds=(grid[max(0,k-1)],grid[min(len(grid)-1,k+1)]),method='bounded',options={'xatol':1.e-12})
    if not scalar.success:raise RuntimeError('radial exponent solve did not converge')
    exponent=float(scalar.x);radial_coefficients,radial_report=radial_fit(exponent)
    if not radial_report['converged']:raise RuntimeError('selected radial amplitudes did not converge')
    design=pair_radial_design(mapped,x,f,exponent)
    coefficients,intermediate_report=solve(design,target,prior=radial_coefficients)
    if checkpoint is not None:checkpoint(dict(stage='intermediate_amplitudes',exponent_per_angstrom=exponent,
        radial_fit=radial_report,intermediate_fit=intermediate_report,
        radial_coefficients=radial_coefficients.tolist(),coefficients=coefficients.tolist(),candidates=history))
    if not intermediate_report['converged']:raise RuntimeError('intermediate amplitudes did not converge; checkpoint retained')
    record=mapped.model.to_dict();amplitudes=coefficients.reshape(ng,3)
    record.pop('beta',None)
    record.update(radial_form='exp-4-6',epsilon_hartree=amplitudes[:,0].tolist(),
        r_min_angstrom=[3.]*ng,alpha=[3*exponent]*ng,
        attraction4_hartree=amplitudes[:,1].tolist(),attraction6_hartree=amplitudes[:,2].tolist())
    record['metadata'].update(radial_fit='positive grouped exp/4/6; radial exponent before intermediate amplitudes',
        radial_reference_angstrom=3.,radial_reference_is_minimum=False,
        physical_domain_qualified=False)
    model=MappedExpPEGaussianModel(mapped.atoms,mapped.recipes,ExpPEGaussianModel.from_dict(record))
    error=mean+np.einsum('nkp,p->nk',design,coefficients)-y
    return model,dict(schema='matrix.capture.radial-linear-fit.v1',exponent_per_angstrom=exponent,
        radial_fit=radial_report,intermediate_fit=intermediate_report,exponent_search=history,
        positive_amplitudes=True,gaussian_parameters_fixed=True,controls_used=False,
        radial_training_indices=radial.tolist(),linear_parameter_count=3*ng,
        radial_evaluation_count=len(grid)+int(scalar.nfev),
        regularization=1.e-4,linear_tolerance=1.e-13,linear_max_iterations=1000,
        training_energy_max=float(abs(error[:,0]).max()),training_gradient_max=float(abs(error[:,1:]).max()),
        production_field_qualified=False)


def fit_gaussian_power_pair(mapped,xyz,frames,observations,*,source_roles,
                            exponent=3.,beta=.5,reference=None,repulsion_scale=1.,inversion_projection=False):
    """One fixed-exponent physical E/G fit; excluded labels are not accepted.

    This is a physical baseline, not a global-kernel surface qualification.
    Reuses native virtual-site jets and NNLS. Charges, widths and site maps
    remain fixed; explicit charge response is removed.
    """
    from scipy.optimize import nnls
    x,f,y=map(lambda a:np.asarray(a,float),(xyz,frames,observations))
    if (x.ndim!=3 or f.ndim!=3 or f.shape[0]!=len(x) or f.shape[2]!=x.shape[1]*3
        or y.shape!=(len(x),1+f.shape[1]) or not len(x)
        or len(source_roles)!=len(x) or any(r!='qm_training' for r in source_roles)
        or not all(np.isfinite(v).all() for v in (x,f,y))):
        raise ValueError('finite QM construction energies and directional gradients only required')
    record=mapped.model.to_dict();ng=len(record['epsilon_hartree'])
    if reference is None:raise ValueError('explicit qualified vdW references required')
    reference=np.broadcast_to(np.asarray(reference,float),(ng,)).copy()
    if not np.isfinite(reference).all() or np.any(reference<=0):raise ValueError('positive finite group vdW references required')
    record.pop('beta',None)
    record.update(radial_form='exp-gaussian-powers',hardness_hartree=None,
        epsilon_hartree=[0.]*ng,r_min_angstrom=reference.tolist(),alpha=(reference*exponent).tolist(),
        attraction4_hartree=[0.]*ng,attraction6_hartree=[0.]*ng,attraction8_hartree=[0.]*ng,
        gaussian_attraction_beta_per_angstrom=beta,repulsion_reference_scale=repulsion_scale)
    zero=MappedExpPEGaussianModel(mapped.atoms,mapped.recipes,ExpPEGaussianModel.from_dict(record))
    def jets(xx,ff):
        e,g,_,_=zero.evaluate_arrays(xx)
        return np.column_stack((e,np.einsum('nka,na->nk',ff,g.reshape(len(xx),-1))))
    mean=jets(x,f)
    design=pair_radial_design(zero,x,f,exponent,reference,form='exp-gaussian-powers',beta=beta,repulsion_scale=repulsion_scale)
    if inversion_projection:
        mean=.5*(mean+jets(-x,-f))
        design=.5*(design+pair_radial_design(zero,-x,-f,exponent,reference,form='exp-gaussian-powers',beta=beta,repulsion_scale=repulsion_scale))
    a=design.reshape(-1,4*ng)/1e-4;rhs=(y-mean).ravel()/1e-4
    scale=np.linalg.norm(a,axis=0)
    if np.any(scale==0):raise ValueError('unobserved physical parameter column')
    floor=np.zeros(4*ng);floor[::4]=1e-12
    matrix=np.vstack((a/scale,1e-4*np.eye(4*ng)))
    target=np.r_[rhs-a@floor,np.zeros(4*ng)]
    z,norm=nnls(matrix,target,maxiter=50*4*ng)
    coefficient=floor+z/scale;amplitude=coefficient.reshape(ng,4)
    record.update(epsilon_hartree=amplitude[:,0].tolist(),attraction4_hartree=amplitude[:,1].tolist(),
        attraction6_hartree=amplitude[:,2].tolist(),attraction8_hartree=amplitude[:,3].tolist())
    record['metadata'].update(radial_fit='fixed-exponent Gaussian powers 4/6/8 and exponential; joint physical E/G NNLS',
        polarization='effective g^4 with fixed Gaussian charges',physical_domain_qualified=False)
    model=MappedExpPEGaussianModel(mapped.atoms,mapped.recipes,ExpPEGaussianModel.from_dict(record))
    residual=matrix@z-target;gradient=matrix.T@residual
    step=max(1.,np.linalg.norm(matrix.T@matrix,ord=np.inf))
    kkt=np.linalg.norm(z-np.maximum(0,z-gradient/step),ord=np.inf)/max(1.,np.linalg.norm(z,ord=np.inf))
    error=mean+np.einsum('nkp,p->nk',design,coefficient)-y
    report=dict(schema='matrix.capture.gaussian-power-physical-fit.v1',exponent_per_angstrom=exponent,
        beta_per_angstrom=beta,reference_angstrom=reference.tolist(),repulsion_reference_scale=repulsion_scale,regularization=1e-8,
        maxiter=50*4*ng,parameter_count=4*ng,relative_projected_kkt=float(kkt),
        optimizer_converged=bool(kkt<=1e-8),objective=float(norm**2),controls_used=False,
        inversion_projection=inversion_projection,charges_fixed=True,charge_response=False,
        training_energy_max=float(abs(error[:,0]).max()),training_gradient_max=float(abs(error[:,1:]).max()),
        physical_field_qualified=False,global_residual_included=False)
    return model,report
