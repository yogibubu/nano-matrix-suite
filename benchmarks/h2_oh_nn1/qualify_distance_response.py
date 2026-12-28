"""Independent closed-data test of a scalar pair-distance angular response.

All angular/SAM chain-rule terms follow from one scalar distance potential.
No source evaluator is constructed; 120-degree packets and probes stay held out.
"""
from pathlib import Path
import argparse
import itertools
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import MASS,CM_PER_HARTREE,save,verified_host
import numpy as np
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.evaluation import build_gic_b_matrix
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows
from reduced_molecular_models import KANG


def run(output):
    verified_host();root=output/'soft_sam_control'
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'owners'))
    from distance_angular_response import squared_pair_distance_jet,fit_distance_angular_response
    d=read_gic_definition_from_xyzin(output/'saddle.xyzin')
    cuts=json.loads((output/'frozen_soft_cut/qualification.json').read_text())
    data=json.loads((output/'torsion/acquisition.json').read_text());reports=[]
    source_identity=json.loads((output/'stationary.json').read_text())['source_sha256']
    prior=json.loads((root/'qualification.json').read_text())
    for arc in (0.,-1.):
        folder=root/f's{arc:+.2f}';ref=dict(np.load(output/'full_coordinate_audit'/f'cartesian_{arc:+.3f}.npz'))
        x=ref['xyz'];pairs=list(itertools.combinations(range(len(x)),2))
        r0,_,_=squared_pair_distance_jet(x,pairs)
        nodes={a:json.loads((folder/f'gradient_{a}.json').read_text()) for a in (60,180)}
        if any(n['source_sha256']!=source_identity for n in nodes.values()):
            raise ValueError('training source identity differs from the acquired reference')
        r180,_,_=squared_pair_distance_jet(np.array(nodes[180]['coordinates_angstrom']),pairs)
        active=int(np.argmax(abs(r180-r0)));scale=(r180[active]-r0[active])/2
        if np.max(abs(np.delete(r180-r0,active)))>1e-9:raise ValueError('angular section changes multiple distances')
        pairs=[p for i,p in enumerate(pairs) if i!=active]+[pairs[active]]
        cut=next(r for r in cuts['profiles'] if r['arc_A_sqrt_amu']==arc)
        first=cut['reference_angular_curvature_cm'];second=None
        if arc==0:
            sf=dict(np.load(output/'saddle_field.npz'))
            L=sf['vectors']/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/abs(sf['frequencies_cm']))
            B=np.array(build_gic_b_matrix(d,coordinates_angstrom=x).rows)
            phase=np.linalg.solve(B@L,np.eye(6)[:,5])
            q4=float(np.einsum('ijkl,i,j,k,l',sf['quartic'],phase,phase,phase,phase))
            # t=1-cos(phi): V''''(0)=-U'(0)+3 U''(0).
            second=(q4+first)/3
        model,audit=fit_distance_angular_response(x,ref['gradient']*CM_PER_HARTREE,ref['hessian']*CM_PER_HARTREE,
            pairs=pairs,active_scale=scale,reference_angular_first=first,reference_angular_second=second,
            training_coordinates=[nodes[a]['coordinates_angstrom'] for a in (60,180)],
            training_relative_energies=[(nodes[a]['source_energy_hartree']-float(ref['energy']))*CM_PER_HARTREE for a in (60,180)],
            training_gradients=np.array([nodes[a]['gradient_hartree_per_A'] for a in (60,180)])*CM_PER_HARTREE)
        # Open the reserved observations only after all coefficients are fixed.
        probe=json.loads((folder/'probe_energy.json').read_text())
        if probe['source_sha256']!=source_identity:raise ValueError('probe source identity differs')
        error=model.cartesian_jet(np.array(probe['coordinates_angstrom']))[0]-(probe['energy_hartree']-float(ref['energy']))*CM_PER_HARTREE
        held=[model.cartesian_jet(np.array(h['coordinates_angstrom']))[0]-(h['energy_hartree']-float(ref['energy']))*CM_PER_HARTREE for h in next(r for r in data['records'] if r['arc']==arc and r['relative_angle_deg']==120)['history']]
        gradient_check=json.loads((folder/'gradient_120.json').read_text())
        y=np.array(gradient_check['coordinates_angstrom']);by=np.array(build_gic_b_matrix(d,coordinates_angstrom=y).rows)
        jy=np.linalg.solve(np.vstack((by,eckart_rigid_constraint_rows(y,MASS))),np.vstack((np.eye(6),np.zeros((6,6)))))
        base=next(r for r in prior['profiles'] if r['arc_A_sqrt_amu']==arc)
        N=np.array(base['reference_SAM_basis']);K=np.array(base['reference_SAM_stiffness_cm'])
        force_error=N.T@jy.T@(model.cartesian_jet(y)[1]-np.array(gradient_check['gradient_hartree_per_A'])*CM_PER_HARTREE)
        residual_energy=float(.5*force_error@np.linalg.solve(K,force_error))
        report=dict(arc_A_sqrt_amu=arc,fit_audit=audit,model=model.to_dict(),
            held_out_force_residual_energy_cm=residual_energy,
            held_out_probe_signed_error_cm=float(error),held_out_120_history_signed_errors_cm=held,
            held_out_data_used_for_fit=False,
            passed=bool(abs(error)<=10 and max(abs(np.array(held)))<=10))
        reports.append(report);save(folder/'distance_response_model.json',model.to_dict())
        save(root/'distance_response_qualification.json',dict(profiles=reports,source_calls=0,molecular_rates_qualified=False,
            SAM_response_fit_qualified=all(r['passed'] for r in reports) and len(reports)==2,
            source_PES_sha256=source_identity,owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[2]/'owners/distance_angular_response.py').read_bytes()).hexdigest(),
            training_angles_deg=[0,60,180],reserved_angle_deg=120,energy_gate_cm=10.))
        print(arc,'probe',error,'held history',held,'twojet',audit['reference_hessian_max_residual'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
