"""Finite torsion fit with geometry-dependent nonbonded radial features.

The 26 authorized electronic jobs are reused. Reserved points do not enter
the least-squares objective or exponent optimization. Radial terms resolve
the sharp steric part that is aliased by a short unrestricted Fourier series.
"""
from pathlib import Path
import argparse, importlib.util, json, socket, sys
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from matrix_gaussian.fchk import _read_fchk_blocks, BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','proposal','fourier_module','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    spec=importlib.util.spec_from_file_location('architect_pair_torsion',a.fourier_module)
    ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
    source=json.loads(a.observations.read_text());plan=json.loads(a.proposal.read_text())
    report={'host':socket.getfqdn(),'new_electronic_jobs':0,'held_out_points_used_in_objective':False,'states':{}}
    for state,record in source['states'].items():
        data=record['observations'];anchor=data[0];field=_read_fchk_blocks(Path(anchor['path']))
        xyz=np.asarray(field['Current cartesian coordinates']).reshape(-1,3)*BOHR_TO_ANGSTROM
        z=np.asarray(field['Atomic numbers']);bonds=np.asarray(plan['central_bonds'])-1;groups=plan['rotating_atom_indices_zero_based']
        def geometries(q):
            q=np.atleast_2d(q);x=np.broadcast_to(xyz,(len(q),*xyz.shape)).copy();vel=np.zeros((len(q),2,*xyz.shape))
            for j,((left,right),ids) in enumerate(zip(bonds,groups)):
                center=xyz[left];axis=xyz[right]-center;axis/=np.linalg.norm(axis);v=xyz[ids]-center
                t=q[:,j,None,None];rot=v[None]*np.cos(t)+np.cross(axis,v)[None]*np.sin(t)+(v@axis)[None,:,None]*axis*(1-np.cos(t))
                x[:,ids]=center+rot;vel[:,j,ids]=np.cross(axis,rot)
            return x,vel
        q=np.asarray([x['phases'] for x in data]);x,vel=geometries(q)
        ii,jj=np.triu_indices(len(xyz),1);delta=x[:,ii]-x[:,jj];r=np.linalg.norm(delta,axis=-1)
        varying=np.ptp(r,axis=0)>1e-5;ii=ii[varying];jj=jj[varying];delta=delta[:,varying];r=r[:,varying]
        dr=np.einsum('npi,njpi->npj',delta/r[...,None],vel[:,:,ii]-vel[:,:,jj])
        kind=np.asarray([0 if z[i]==z[j]==6 else 2 if z[i]==z[j]==1 else 1 for i,j in zip(ii,jj)])
        y=np.column_stack([(np.asarray([x['energy'] for x in data])-anchor['energy'])*CM_PER_HARTREE,np.asarray([x['gradient'] for x in data])*CM_PER_HARTREE])
        train=np.asarray([x['purpose']=='fit' for x in data]);candidates=[]
        for order in (1,2):
            for mixed in (False,True):
                waves=[(2*k,0) for k in range(1,order+1)]+[(0,2*k) for k in range(1,order+1)]
                if mixed:waves += [(2,2),(2,-2)]
                angular=np.asarray([[ref._fourier_constraint_row(v,waves,d) for d in ((),(0,),(1,))] for v in q])
                def design(exponents):
                    [angular];columns=[]
                    for k in range(3):
                        mask=kind==k;rr=r[:,mask];dd=dr[:,mask]
                        f=np.exp(-exponents[k]*(rr-2.));df=-exponents[k]*f
                        columns.append(np.column_stack([f.sum(1),(df[...,None]*dd).sum(1)]))
                        f=1/(rr**6+2.**6);df=-6*rr**5*f*f
                        columns.append(np.column_stack([f.sum(1),(df[...,None]*dd).sum(1)]))
                    return np.concatenate([angular,np.stack(columns,axis=-1)],axis=-1)
                def solve(logb,details=False):
                    D=design(np.exp(logb));scale=np.linalg.norm(D[train].reshape(-1,D.shape[-1]),axis=0);scale=np.maximum(scale,1e-30)
                    A=D/scale;C=A[0];target=y[0];part=np.linalg.lstsq(C,target,rcond=1e-12)[0];free=null_space(C)
                    system=A[train].reshape(-1,A.shape[-1]);rhs=y[train].ravel();reduced=system@free
                    coeff=part+free@np.linalg.lstsq(reduced,rhs-system@part,rcond=1e-11)[0]
                    residual=system@coeff-rhs
                    if details:return D@(coeff/scale),coeff/scale,int(np.linalg.matrix_rank(reduced)),free.shape[1],D
                    return residual
                fits=[]
                for start in (1.,2.,4.):
                    fit=least_squares(solve,np.log([start]*3),bounds=(np.log(.3),np.log(12.)),max_nfev=150,ftol=1e-9,xtol=1e-9,gtol=1e-7)
                    fits.append(fit)
                fit=min(fits,key=lambda f:f.fun@f.fun);prediction,coeff,rank,nfree,D=solve(fit.x,True);err=prediction-y
                errors={}
                for purpose,mask in (('fit',train),('validation',~train)):
                    errors[purpose]={'maximum_energy_error_cm':float(abs(err[mask,0]).max()),'maximum_gradient_error_cm_per_rad':float(abs(err[mask,1:]).max())}
                c={'axial_order':order,'mixed':mixed,'pair_exponents_per_angstrom':np.exp(fit.x).tolist(),'waves':waves,'coefficients_cm':coeff.tolist(),'fit_rank':rank,'free_linear_parameters':nfree,'training_cost':float(fit.fun@fit.fun),'errors':errors,
                    'qualified':rank==nfree and errors['validation']['maximum_energy_error_cm']<=50 and errors['validation']['maximum_gradient_error_cm_per_rad']<=250}
                candidates.append(c);print(state,order,mixed,errors,flush=True)
        report['states'][state]={'candidates':candidates,'variable_pairs':len(ii),'reference_coordinates_angstrom':xyz.tolist(),'pair_indices':np.column_stack([ii,jj]).tolist(),'pair_kind':kind.tolist()}
    a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
