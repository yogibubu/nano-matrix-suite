"""Closed-data native response check; no source evaluator or acquisition path.

The historical relaxed points are energy/gradient observations, never asserted
 to lie on an IRC section. All 120-degree records remain independent checks.
The finite candidate dictionary, weighting and support cap are fixed below.
"""
from pathlib import Path
import argparse
import itertools
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import MASS,CM_PER_HARTREE,save,verified_host
import numpy as np
from scipy.linalg import null_space
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.evaluation import build_gic_b_matrix,evaluate_gic_values
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows
from matrix_dvr.anchored_periodic_eg import AnchoredPeriodicEG,fit_anchored_periodic_eg


def run(output):
    verified_host()
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'owners'))
    from native_sparse_fit import fit_native_sparse_refinement
    d=read_gic_definition_from_xyzin(output/'saddle.xyzin')
    acquisition=json.loads((output/'torsion/acquisition.json').read_text())
    cuts=json.loads((output/'frozen_soft_cut/qualification.json').read_text())
    oldc=np.zeros((2,6));oldc[0,[3,4]]=[1,-1];oldc[1,5]=1
    oldN=null_space(oldc)
    # Local native displacements: inverse stretches and regular sine bends.
    powers=[]
    for degree in (2,3,4):
        for indices in itertools.combinations_with_replacement(range(5),degree):
            if len(set(indices))<=2:
                powers.append(tuple(indices.count(i) for i in range(5)))
    reports=[]
    for arc in (0.,-1.):
        folder=output/'soft_sam_control'/f's{arc:+.2f}'
        ref=dict(np.load(output/'full_coordinate_audit'/f'cartesian_{arc:+.3f}.npz'))
        q0=np.array(evaluate_gic_values(d,coordinates_angstrom=ref['xyz']))
        cut=next(r for r in cuts['profiles'] if r['arc_A_sqrt_amu']==arc)
        potential=AnchoredPeriodicEG.from_dict(cut['model'])
        def rawq(x):
            v=np.array(evaluate_gic_values(d,coordinates_angstrom=x))-q0
            v[5]=np.arctan2(np.sin(v[5]),np.cos(v[5]));return v
        def jac(x):
            B=np.array(build_gic_b_matrix(d,coordinates_angstrom=x).rows)
            return np.linalg.solve(np.vstack((B,eckart_rigid_constraint_rows(x,MASS))),np.vstack((np.eye(6),np.zeros((6,6)))))
        J=jac(ref['xyz']);f0=J.T@ref['gradient']*CM_PER_HARTREE
        nodes={a:json.loads((folder/f'gradient_{a}.json').read_text()) for a in (60,180)}
        # Force interpolation is fitted only to the two training angles and center.
        force=np.array([f0[:5],*[ (jac(np.array(nodes[a]['coordinates_angstrom'])).T@np.array(nodes[a]['gradient_hartree_per_A'])*CM_PER_HARTREE)[:5] for a in (60,180)]])
        # Exact angular cubic anchor at the saddle; zero at other reference is
        # deliberately not asserted exact, and the check below must qualify it.
        if arc==0:
            from reduced_molecular_models import KANG
            sf=dict(np.load(output/'saddle_field.npz'))
            L=sf['vectors']/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/abs(sf['frequencies_cm']))
            R=np.linalg.pinv(L*np.repeat(np.sqrt(MASS),3)[:,None])@(J*np.repeat(np.sqrt(MASS),3)[:,None])
            cub=np.einsum('abc,ai,b,c->i',sf['cubic'],R,R[:,5],R[:,5])[:5]
        else:cub=np.zeros(5)
        fm=[fit_anchored_periodic_eg(np.deg2rad([0,60,180]),force[:,i],None,reference_energy_cm=f0[i],reference_torque_cm=0.,reference_curvature_cm=cub[i],reflection_even=True,fourier_degree=3)[0] for i in range(5)]
        # Baseline quadratic reconstructed from stored Cartesian two-jet.
        from matrix_smith.frozen_gic_realization import frozen_gic_realization
        from matrix_smith.curvilinear_hessian import curvilinear_hessian
        realization=frozen_gic_realization(d,ref['xyz'],MASS,J,folder/'closed_data_geometry')
        _,A,A2=realization(np.zeros(6))
        H=curvilinear_hessian(ref['hessian'],A,ref['gradient'],second_back_transform=A2)*CM_PER_HARTREE
        def base(v):
            z=v[:5];F=np.array([m.evaluate(v[5]) for m in fm])
            return float(potential.evaluate(v[5])+F@z+.5*z@H[:5,:5]@z),F+H[:5,:5]@z
        def dictionary(v):
            z=v[:5];u=np.sin(z);du=np.cos(z)
            for i in (0,3,4):
                r=q0[i];u[i]=r*z[i]/(r+z[i]);du[i]=r*r/(r+z[i])**2
            gate=(1-np.cos(v[5]))**2
            values=[];gradients=[]
            for p in powers:
                values.append(gate*np.prod(u**p));g=np.zeros(5)
                for j in range(5):
                    if p[j]:
                        pp=np.array(p);pp[j]-=1
                        g[j]=gate*p[j]*du[j]*np.prod(u**pp)
                gradients.append(g)
            return np.array(values),np.array(gradients).T
        rows=[];targets=[]
        for rec in acquisition['records']:
            if rec['arc']!=arc or rec['relative_angle_deg'] not in (60,180):continue
            for h in rec['history'][1:]:
                v=rawq(np.array(h['coordinates_angstrom']));bv,bg=base(v);dv,dg=dictionary(v)
                rows.append(dv);targets.append((h['energy_hartree']-float(ref['energy']))*CM_PER_HARTREE-bv)
                rows.extend(.03*(oldN[:5].T@dg));targets.extend(.03*(np.array(h['SAM_gradient_cm'])-oldN[:5].T@bg))
        design=np.array(rows);target=np.array(targets)
        active=np.linalg.norm(design,axis=0)>1e-14;design=design[:,active]
        fit=fit_native_sparse_refinement(design,target,max_terms=min(20,*design.shape),condition_limit=1e8,
            stop_when=lambda c:bool(np.max(abs(design@c-target))<=1.))
        size=max(fit.coefficients_by_size);coef=np.zeros(len(powers));coef[active]=fit.coefficients(size,design.shape[1])
        # Validation opened only after training and support selection are complete.
        checks=[]
        for h in next(r for r in acquisition['records'] if r['arc']==arc and r['relative_angle_deg']==120)['history']:
            v=rawq(np.array(h['coordinates_angstrom']));bv,_=base(v);dv,_=dictionary(v)
            checks.append(abs(bv+dv@coef-(h['energy_hartree']-float(ref['energy']))*CM_PER_HARTREE))
        probe=json.loads((folder/'probe_energy.json').read_text());v=rawq(np.array(probe['coordinates_angstrom']));bv,_=base(v);dv,_=dictionary(v)
        err=abs(bv+dv@coef-(probe['energy_hartree']-float(ref['energy']))*CM_PER_HARTREE)
        report=dict(arc_A_sqrt_amu=arc,terms=size,training_max_weighted_residual_cm=float(max(abs(design@coef[active]-target))),
            held_out_probe_error_cm=float(err),held_out_history_errors_cm=checks,
            passed=bool(err<=10 and max(checks)<=10),condition=fit.condition_by_size[size],
            held_out_data_used_for_fit=False,powers=powers,coefficients=coef,
            refinement_vanishes_through_fourth_order=True)
        reports.append(report)
        save(output/'soft_sam_control/closed_data_qualification.json',dict(profiles=reports,
            source_evaluations=0,gradient_weight_coordinate=.03,maximum_support=20,
            molecular_rates_qualified=False))
        print(arc,'probe',err,'all held-out',max(checks),'training',report['training_max_weighted_residual_cm'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
