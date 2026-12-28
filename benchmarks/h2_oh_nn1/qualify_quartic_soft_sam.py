"""Closed-data test of a cubic/quartic-anchored periodic SAM response.

The phase dependence of SAM stiffness uses ARCHITECT's existing positive
matrix-exponential response. No eigenvalue of an acquired field is repaired.
No potential evaluator is accepted: both original probe energies stay held out.
"""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import MASS,CM_PER_HARTREE,save,verified_host
import numpy as np
from reduced_molecular_models import KANG
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.evaluation import build_gic_b_matrix,evaluate_gic_values
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows
from matrix_dvr.anchored_periodic_eg import fit_anchored_periodic_eg,AnchoredPeriodicEG


def run(output):
    verified_host();root=output/'soft_sam_control'
    prior=json.loads((root/'qualification.json').read_text())
    cuts=json.loads((output/'frozen_soft_cut/qualification.json').read_text())
    d=read_gic_definition_from_xyzin(output/'saddle.xyzin')
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'owners'))
    from reaction_path_hessian_fit import PositiveNativeHessianResponseFit
    reports=[];phi=np.deg2rad([0,60,120,180]);grid=np.linspace(0,2*np.pi,513)
    for arc in (0.,-1.):
        base=next(r for r in prior['profiles'] if r['arc_A_sqrt_amu']==arc)
        folder=root/f's{arc:+.2f}';K=np.array(base['reference_SAM_stiffness_cm']);N=np.array(base['reference_SAM_basis'])
        ref=dict(np.load(output/'full_coordinate_audit'/f'cartesian_{arc:+.3f}.npz'))
        if arc==0.:
            source=dict(np.load(output/'saddle_field.npz'));freq=abs(source['frequencies_cm'])
            sx=source['coordinates_angstrom'];vectors=source['vectors']
        else:
            source=dict(np.load(output/'path/node_-0.80000.npz'));freq=source['geometric_frequencies_cm']
            sx=source['coordinates_angstrom'];vectors=source['vectors']
        B=np.array(build_gic_b_matrix(d,coordinates_angstrom=sx).rows)
        J=np.linalg.solve(np.vstack((B,eckart_rigid_constraint_rows(sx,MASS))),np.vstack((np.eye(6),np.zeros((6,6)))))
        L=vectors/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/freq)
        weights=np.repeat(np.sqrt(MASS),3)[:,None]
        R=np.linalg.pinv(weights*L)@(weights*J)
        S=R@N;phase=R[:,5]
        C=np.einsum('abc,ai,b,c->i',source['cubic'],S,phase,phase)
        Q=np.einsum('abcd,ai,bj,c,d->ij',source['quartic'],S,S,phase,phase)
        Csam=np.einsum('abc,ai,bj,ck->ijk',source['cubic'],S,S,S)
        Qsam=np.einsum('abcd,ai,bj,ck,dl->ijkl',source['quartic'],S,S,S,S)
        bx=np.array(build_gic_b_matrix(d,coordinates_angstrom=ref['xyz']).rows)
        jx=np.linalg.solve(np.vstack((bx,eckart_rigid_constraint_rows(ref['xyz'],MASS))),np.vstack((np.eye(6),np.zeros((6,6)))))
        forces=[N.T@jx.T@ref['gradient']*CM_PER_HARTREE];nodes={}
        for angle in (60,120,180):
            packet=json.loads((folder/f'gradient_{angle}.json').read_text());y=np.array(packet['coordinates_angstrom'])
            by=np.array(build_gic_b_matrix(d,coordinates_angstrom=y).rows)
            jy=np.linalg.solve(np.vstack((by,eckart_rigid_constraint_rows(y,MASS))),np.vstack((np.eye(6),np.zeros((6,6)))))
            forces.append(N.T@jy.T@np.array(packet['gradient_hartree_per_A'])*CM_PER_HARTREE);nodes[angle]=y
        forces=np.array(forces);models=[]
        for i in range(4):
            m,_=fit_anchored_periodic_eg(phi[[0,1,3]],forces[[0,1,3],i],None,
                reference_energy_cm=forces[0,i],reference_torque_cm=0.,reference_curvature_cm=C[i],
                reflection_even=True,fourier_degree=3)
            models.append(m)
        eig,U=np.linalg.eigh(K);half=(U*np.sqrt(eig))@U.T;inverse=(U/np.sqrt(eig))@U.T
        response=PositiveNativeHessianResponseFit(half,np.array([inverse@Q@inverse]),
            dict(source='acquired semidiagonal quartic; exact at TS, nearest common-chart transport at entrance'))
        probe=json.loads((folder/'probe_energy.json').read_text());y=nodes[120]
        dq=np.array(evaluate_gic_values(d,coordinates_angstrom=np.array(probe['coordinates_angstrom'])))-np.array(evaluate_gic_values(d,coordinates_angstrom=y))
        dq[5]=np.arctan2(np.sin(dq[5]),np.cos(dq[5]));z=np.linalg.lstsq(N,dq,rcond=None)[0]
        F=np.array([m.evaluate(phi[2]) for m in models]);Kphi=response.evaluate([1-np.cos(phi[2])])
        cut=next(r for r in cuts['profiles'] if r['arc_A_sqrt_amu']==arc);potential=AnchoredPeriodicEG.from_dict(cut['model'])
        cubic=np.einsum('ijk,i,j,k',Csam,z,z,z)/6
        quartic=np.einsum('ijkl,i,j,k,l',Qsam,z,z,z,z)/24
        predicted=float(ref['energy'])+(potential.evaluate(phi[2])+F@z+.5*z@Kphi@z+cubic+quartic)/CM_PER_HARTREE
        error=abs(predicted-probe['energy_hartree'])*CM_PER_HARTREE
        ferr=F-forces[2];gridforces=np.array([m.evaluate(grid) for m in models]).T
        stiffness=np.array([response.evaluate([1-np.cos(q)]) for q in grid])
        shift=-np.linalg.solve(stiffness,gridforces[:,:,None])[:,:,0]
        correction=.5*np.sum(gridforces*shift,axis=1)
        report=dict(arc_A_sqrt_amu=arc,held_out_probe_error_cm=float(error),probe_gate_passed=bool(error<=10.),
            held_out_force_residual_energy_cm=float(.5*ferr@np.linalg.solve(Kphi,ferr)),
            SAM_cubic_probe_term_cm=float(cubic),SAM_quartic_probe_term_cm=float(quartic),
            model_uses_cubic_and_quartic_anchors=True,acquired_curvatures_clipped=False,
            field_source_arc_A_sqrt_amu=0. if arc==0 else -.8,
            reference_stiffness_cm=K,phase_stiffness_second_derivative_cm=Q,
            force_models=[m.to_dict() for m in models],stiffness_response_coefficients=response.coefficients,
            held_out_energies_used_for_fit=False)
        np.savez_compressed(folder/'quartic_periodic_model.npz',phi=grid,forces_cm=gridforces,
            stiffness_cm=stiffness,quadratic_SAM_displacement=shift,quadratic_correction_cm=correction,
            SAM_cubic=Csam,SAM_quartic=Qsam)
        reports.append(report);save(root/'quartic_qualification.json',dict(profiles=reports,
            source_PES_evaluations=0,source_Hessians=0,molecular_rates_qualified=False))
        print(arc,'quartic-anchored probe error',error,'force residual',report['held_out_force_residual_energy_cm'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
