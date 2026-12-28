"""Training-only radial E/G comparison before multidimensional refinement.

Exp/4/6 reuses the native contact fitter's positive linear amplitudes and
bounded scalar exponent search. Electronic controls never enter this owner.
The resulting effective radial profiles are not multidimensional pair fields.
"""
import numpy as np
from scipy.optimize import least_squares, lsq_linear, minimize_scalar
from matrix_engines.capture_radial_forms import exp46_features, radial_value_derivative
from matrix_engines.exppe_gaussian import BOHR_ANGSTROM


def fit_radial_profile(radius_angstrom, energies_hartree, radial_gradient_au, *,
                       form, source_roles, energy_tolerance=1.e-4, gradient_tolerance=1.e-4):
    r,e,g=map(lambda a:np.asarray(a,float),(radius_angstrom,energies_hartree,radial_gradient_au))
    if (r.ndim!=1 or len(r)<4 or e.shape!=r.shape or g.shape!=r.shape
            or not np.isfinite(np.r_[r,e,g]).all() or np.any(r<=0) or np.any(np.diff(r)<=0)
            or len(source_roles)!=len(r) or any(role!='qm_training' for role in source_roles)
            or not np.isfinite([energy_tolerance,gradient_tolerance]).all()
            or min(energy_tolerance,gradient_tolerance)<=0):
        raise ValueError('four ordered finite QM training energies and radial gradients required')
    reference=float(r[0]);y=np.r_[e/energy_tolerance,g/gradient_tolerance]
    attempts=[]
    if form=='exp-4-6':
        def solve(b):
            value,derivative=exp46_features(r,b,reference)
            design=np.vstack((value/energy_tolerance,derivative*BOHR_ANGSTROM/gradient_tolerance))
            scale=np.linalg.norm(design,axis=0)
            fit=lsq_linear(design/scale,y,bounds=(0,np.inf),tol=1.e-13,max_iter=1000)
            if not fit.success:raise RuntimeError('positive contact-amplitude fit did not converge')
            return float(np.sum((design@(fit.x/scale)-y)**2)),fit.x/scale,design/scale
        grid=np.geomspace(.05,20.,129)
        k=min(range(len(grid)),key=lambda i:solve(grid[i])[0])
        search=minimize_scalar(lambda b:solve(b)[0],bounds=(grid[max(0,k-1)],grid[min(len(grid)-1,k+1)]),
                               method='bounded',options={'xatol':1.e-12})
        cost,amplitudes,design=solve(float(search.x))
        parameters=np.r_[search.x,amplitudes]
        converged=bool(search.success)
        numerical=dict(exponent_bounds_per_angstrom=[.05,20.],exponent_grid_size=129,
            scalar_tolerance=1.e-12,linear_tolerance=1.e-13,linear_max_iterations=1000,
            scaled_linear_condition=float(np.linalg.cond(design)),linear_rank=int(np.linalg.matrix_rank(design)))
        algorithm='native positive linear amplitudes and bounded scalar exponent search; joint E/G observations'
    elif form in ('exppe','double-exponential'):
        def physical(v):
            p=np.exp(v)
            if form=='double-exponential':p[3]=p[2]/(1+np.exp(-v[3]))
            return p
        def residual(v):
            value,derivative=radial_value_derivative(form,r,physical(v))
            return np.r_[(value-e)/energy_tolerance,(derivative*BOHR_ANGSTROM-g)/gradient_tolerance]
        for alpha in (8.,16.):
            initial=np.log([max(1.e-5,min(.1,float(np.max(abs(e))))),float(r[np.argmin(e)]),alpha])
            lower=np.log([1.e-8,.8,4.01]);upper=np.log([.2,12.,40.])
            if form=='double-exponential':
                initial=np.r_[initial,0.];lower=np.r_[lower,np.log(.05/.95)];upper=np.r_[upper,np.log(.95/.05)]
            result=least_squares(residual,initial,bounds=(lower,upper),method='trf',jac='2-point',
                loss='linear',x_scale='jac',max_nfev=500,ftol=1.e-9,xtol=1.e-9,gtol=1.e-8)
            attempts.append(dict(parameters=physical(result.x).tolist(),objective=float(2*result.cost),
                converged=bool(result.success),nfev=int(result.nfev),optimality=float(result.optimality)))
        best=min(attempts,key=lambda row:row['objective'])
        parameters=np.array(best['parameters']);cost=best['objective'];converged=best['converged']
        numerical=dict(attempts=attempts,max_nfev=500)
        algorithm='bounded trust-region reflective least squares; joint E/G observations'
    else:raise ValueError('unknown radial comparison form')
    value,derivative=radial_value_derivative(form,r,parameters,reference_angstrom=reference)
    return dict(schema='matrix.capture.radial-profile-fit.v1',form=form,parameters=parameters.tolist(),
        reference_angstrom=reference,minimum_acquired_radius_angstrom=float(r[0]),
        maximum_acquired_radius_angstrom=float(r[-1]),objective=float(cost),optimizer_converged=converged,
        algorithm=algorithm,numerical=numerical,
        max_energy_error_hartree=float(np.max(abs(value-e))),
        max_radial_gradient_error_au=float(np.max(abs(derivative*BOHR_ANGSTROM-g))),
        controls_used=False,scope='effective fixed-orientation radial profile; no multidimensional release')


def evaluate_radial_profile(model, radius_angstrom):
    """Evaluate only inside the acquired radial interval, including endpoints."""
    r=np.asarray(radius_angstrom,float)
    if (model.get('schema')!='matrix.capture.radial-profile-fit.v1'
            or not np.isfinite(r).all()
            or np.any(r<model['minimum_acquired_radius_angstrom'])
            or np.any(r>model['maximum_acquired_radius_angstrom'])):
        raise ValueError('radial-profile evaluation requires the acquired finite interval')
    return radial_value_derivative(model['form'],r,model['parameters'],
                                   reference_angstrom=model['reference_angstrom'])


def compare_radial_profiles(radii, energies, radial_gradients, *, source_roles):
    r,e,g=map(lambda a:np.asarray(a,float),(radii,energies,radial_gradients))
    fits=[]
    for form in ('exppe','double-exponential','exp-4-6'):
        fit=fit_radial_profile(r,e,g,form=form,source_roles=source_roles)
        deleted=[]
        for omitted in range(1,len(r)-1):
            keep=np.delete(np.arange(len(r)),omitted)
            model=fit_radial_profile(r[keep],e[keep],g[keep],form=form,source_roles=[source_roles[i] for i in keep])
            value,derivative=evaluate_radial_profile(model,r[omitted:omitted+1])
            errors=np.array([value[0]-e[omitted],derivative[0]*BOHR_ANGSTROM-g[omitted]])
            norm=float(np.linalg.norm(errors/1.e-4))
            deleted.append(dict(index=omitted,errors=errors.tolist(),optimizer_converged=model['optimizer_converged'],
                huber_score=(norm**2 if norm<=1 else 2*norm-1)/2))
        fit['deleted_interior_training_nodes']=deleted
        fit['training_cv']=float(np.mean([row['huber_score'] for row in deleted]))
        fit['all_optimizers_converged']=fit['optimizer_converged'] and all(row['optimizer_converged'] for row in deleted)
        fits.append(fit)
    admissible=[fit for fit in fits if fit['all_optimizers_converged']]
    return dict(fits=fits,preferred_by_training_cv=min(admissible,key=lambda row:row['training_cv'])['form'] if admissible else None,
        independent_controls_used=False,production_field_qualified=False)
