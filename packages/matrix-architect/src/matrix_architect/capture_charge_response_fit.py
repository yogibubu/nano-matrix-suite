"""Fit Gaussian split-charge response to immutable electrostatic probes.

Reference charge constraints and the response graph are supplied by their
owners. Native ZAFF Gaussian matrices include the finite diagonal self terms.
Permanent charges are eliminated linearly; only positive channel hardnesses
enter the outer nonlinear optimization. Excluded potentials never enter it.
"""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize


def fit_gaussian_response_potentials(probe_blocks, potentials, coulomb_matrices,
        incidence_matrices, reference_bias_operators, hardness_groups, *,
        isolated_probe_blocks, isolated_potentials, charge_constraint_matrix,
        charge_constraint_values, initial_charges, validation_indices,
        hardness_bounds=(.001, 100.), isolated_weight=10., charge_prior_weight=.01,
        potential_scale=1.e-3, max_iterations=300):
    """Return fitted q0, channel hardnesses and validation/provenance metrics.

    At geometry n, q = [I-B (H+B.T J B)^-1 (B.T J-D)] q0,
    where D q0 is the constant native channel bias. The caller provides
    differentiable site kinematics and distinct isolated/dimer probe data;
    this owner performs no electronic calculation or site perception.
    """
    import torch
    blocks=tuple(np.asarray(p,float)for p in probe_blocks)
    targets=tuple(np.asarray(v,float)for v in potentials)
    isolated=tuple(np.asarray(p,float)for p in isolated_probe_blocks)
    isolated_values=tuple(np.asarray(v,float)for v in isolated_potentials)
    J,B,D=map(lambda v:np.asarray(v,float),(coulomb_matrices,incidence_matrices,reference_bias_operators))
    q0=np.asarray(initial_charges,float);C=np.asarray(charge_constraint_matrix,float);cv=np.asarray(charge_constraint_values,float)
    held=np.asarray(validation_indices);groups=np.asarray(hardness_groups)
    n,ns=J.shape[:2] if J.ndim==3 else (0,0)
    nc=B.shape[-1]if B.ndim==3 else 0
    if (not n or J.shape!=(n,ns,ns) or B.shape!=(n,ns,nc) or not nc
            or D.shape!=(n,nc,ns) or len(blocks)!=n or len(targets)!=n
            or q0.shape!=(ns,) or C.ndim!=2 or C.shape[1]!=ns or cv.shape!=(len(C),)
            or groups.shape!=(nc,) or groups.dtype.kind not in 'iu' or np.any(groups<0)
            or held.ndim!=1 or held.dtype.kind not in 'iu' or not len(held)
            or len(set(held))!=len(held) or np.any(held<0) or np.any(held>=n)
            or not isolated or len(isolated)!=len(isolated_values)
            or not all(p.ndim==2 and p.shape[1]==ns and len(p)>0 and v.shape==(len(p),)
                       for p,v in zip(blocks+isolated,targets+isolated_values))
            or not all(np.all(np.isfinite(v))for v in (J,B,D,q0,C,cv)+blocks+targets+isolated+isolated_values)
            or not np.allclose(J,J.transpose(0,2,1),atol=1.e-12,rtol=0)
            or not 0<hardness_bounds[0]<hardness_bounds[1]
            or min(isolated_weight,charge_prior_weight,potential_scale)<=0):
        raise ValueError('finite compatible probe and native Gaussian response blocks with excluded indices required')
    train=np.array([i for i in range(n)if i not in held])
    if not len(train):raise ValueError('training configurations required')
    qref=q0+np.linalg.lstsq(C,cv-C@q0,rcond=None)[0]
    if not np.allclose(C@qref,cv,atol=1.e-10,rtol=0):raise ValueError('inconsistent charge constraints')
    free=null_space(C)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64)
    jt,bt,dt=tensor(J[train]),tensor(B[train]),tensor(D[train])
    group=torch.as_tensor(groups,dtype=torch.long)
    p=[tensor(blocks[i])for i in train];y=[tensor(targets[i])for i in train]
    pi=[tensor(a)for a in isolated];yi=[tensor(v)for v in isolated_values]
    ref,N=tensor(qref),tensor(free);eye=torch.eye(ns,dtype=torch.float64)
    def solve(z,details=False):
        hard=torch.exp(z)[group]
        lhs=torch.diag(hard)[None]+bt.transpose(1,2)@jt@bt
        transfer=bt.transpose(1,2)@jt-dt
        maps=eye[None]-bt@torch.linalg.solve(lhs,transfer)
        designs=[a@m for a,m in zip(p,maps)]+pi
        weights=[1/(potential_scale*np.sqrt(len(a)))for a in p]+[np.sqrt(isolated_weight)/(potential_scale*np.sqrt(len(a)))for a in pi]
        AA=torch.cat([a*w for a,w in zip(designs,weights)])
        yy=torch.cat([v*w for v,w in zip(y+yi,weights)])
        if N.shape[1]:
            a=AA@N;rhs=yy-AA@ref
            coeff=torch.linalg.solve(a.T@a+charge_prior_weight*torch.eye(N.shape[1],dtype=torch.float64),a.T@rhs)
            q=ref+N@coeff
        else:
            coeff=torch.zeros(0,dtype=torch.float64);q=ref
        error=AA@q-yy
        loss=.5*(error@error+charge_prior_weight*(coeff@coeff))
        return (loss,q,hard) if details else loss
    nh=int(groups.max())+1;choices=[]
    for start in (.03,1.,10.):
        def objective(z):
            variable=tensor(z).requires_grad_();loss=solve(variable);loss.backward()
            return float(loss.detach()),variable.grad.detach().numpy()
        result=minimize(objective,np.full(nh,np.log(start)),jac=True,method='L-BFGS-B',
            bounds=[tuple(np.log(hardness_bounds))]*nh,options=dict(maxiter=max_iterations,ftol=1.e-12,gtol=1.e-8))
        choices.append(result)
    result=min(choices,key=lambda v:v.fun)
    loss,q,hard=solve(tensor(result.x),True);q=q.detach().numpy();hard=hard.detach().numpy()
    maps=np.eye(ns)[None]-B@np.linalg.solve(np.diag(hard)[None]+B.transpose(0,2,1)@J@B,B.transpose(0,2,1)@J-D)
    charges=maps@q
    errors=[a@v-y for a,v,y in zip(blocks,charges,targets)]
    def stats(indices):
        return dict(potential_rms_hartree_per_e=float(np.sqrt(np.mean([np.mean(errors[i]**2)for i in indices]))),
                    potential_max_hartree_per_e=float(max(np.max(abs(errors[i]))for i in indices)))
    report=dict(optimizer_converged=bool(result.success),iterations=int(result.nit),
        training=stats(train),validation=stats(held),charge_constraint_residual=float(max(abs(C@q-cv),default=0.)),
        maximum_abs_reference_charge_e=float(max(abs(q))),maximum_abs_responding_charge_e=float(np.max(abs(charges))),
        minimum_hardness_hartree=float(min(hard)),hardness_bounds=list(hardness_bounds),
        excluded_targets_used_for_selection=False,isolated_weight=float(isolated_weight),
        charge_prior_weight=float(charge_prior_weight),fitted_observable='electrostatic potential of supplied saved densities',
        molecular_pes_qualified=False)
    return q,hard,charges,report
