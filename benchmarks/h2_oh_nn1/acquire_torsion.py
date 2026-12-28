"""Execute the six approved NN1 angular configurations, with a hard budget.

Finite rotations and constrained GIC realization use the existing benchmark
and SMITH owners. Only four SAM coordinates relax. The reference SAM field
preconditions gradient steps; no angular Hessian is acquired.
"""
from pathlib import Path
import argparse
import json
import sys
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_benchmark import (NN1, MASS, CM_PER_HARTREE, EH_KCAL,
                           definition, save, verified_host)
import numpy as np
from scipy.linalg import null_space
from reduced_molecular_models import KANG
from qualify_public_pes import gradient
from oh_ch3oh_periodic_geometry import rotate
from matrix_smith.evaluation import build_gic_b_matrix, evaluate_gic_values
from matrix_smith.eckart_chart import build_eckart_constrained_gic_chart
from matrix_smith.numerics import _primitive_value
from matrix_smith.local_torsion import build_local_torsion_section


def run(source, output, planpath):
    verified_host()
    plan=json.loads(planpath.read_text())
    if (plan['status']!='approved_by_user' or plan['new_configurations']!=6
            or plan['maximum_energy_gradient_packets']!=30
            or plan['anchor_arcs_A_sqrt_amu']!=[0.,-1.]
            or plan['relative_angles_deg']!=[60,120,180]):
        raise ValueError('The approved six-configuration plan is required')
    stationary=json.loads((output/'stationary.json').read_text())
    d=definition(np.array(stationary['coordinates_angstrom']),output)
    phase=[i for i,g in enumerate(d.gics) if g.family=='TORSION'][0]
    # This acquisition describes an ordinary physical rotor. Its historical
    # NN1 assignment was not qualified: a TORSION GIC label is insufficient.
    ids={p.identifier:p for p in d.primitives}
    terms=d.gics[phase].coefficients
    if len(terms)!=1 or ids[terms[0][0]].function!='D':
        raise ValueError('a separately qualified physical torsion is required')
    bond=ids[terms[0][0]].atoms[1:3]
    build_local_torsion_section(d,np.array(stationary['coordinates_angstrom']),
        MASS,central_bonds=[bond])
    pes=NN1(source,output/'build'); folder=output/'torsion';folder.mkdir(exist_ok=True)
    # The two reacting stretches are retained explicitly by automatic SMITH.
    reactive=[i for i,g in enumerate(d.gics) if g.family=='TS_REACTIVE']
    if len(reactive)!=2:
        reactive=[i for i,g in enumerate(d.gics) if 'TSRe' in g.name]
    if len(reactive)!=2:raise ValueError('two explicit reactive stretches required')
    constraints=np.zeros((2,6));constraints[0,reactive]=[1.,-1.];constraints[1,phase]=1.
    N=null_space(constraints)
    allrecords=[]
    for arc in plan['anchor_arcs_A_sqrt_amu']:
        field=dict(np.load(output/'path_sam'/f'node_{arc:+.5f}.npz'))
        x=field['coordinates_angstrom'];w=field['geometric_frequencies_cm']
        B0=np.asarray(build_gic_b_matrix(d,coordinates_angstrom=x).rows)
        L=field['vectors']/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/w)
        A=np.linalg.pinv(B0@L)@N
        stiffness=A.T@field['hessian']@A
        if np.linalg.eigvalsh(stiffness).min()<=0:raise ValueError('reference SAM stiffness must be positive')
        for angle in plan['relative_angles_deg']:
            node=folder/f's{arc:+.2f}_phi{angle:03d}';node.mkdir(exist_ok=True)
            final=node/'result.json'
            if final.exists():allrecords.append(json.loads(final.read_text()));continue
            y=rotate(x,dict(axis=(0,2),moving=(3,),label='NN1_geometric_phase'),np.deg2rad(angle))
            local=replace(d,primitives=tuple(replace(p,chart='PERIODIC_CONTINUATION',
                chart_reference_radian=float(_primitive_value(p,y))) if p.function=='D' else p for p in d.primitives))
            chart=build_eckart_constrained_gic_chart(local,y,MASS,tolerance=2e-12)
            initial=np.asarray(evaluate_gic_values(local,coordinates_angstrom=y))
            z=np.zeros(4);inverse=np.linalg.inv(stiffness);history=[];last=None
            for iteration in range(5):
                packet=node/f'packet_{iteration}.json'
                if packet.exists():record=json.loads(packet.read_text());z=np.asarray(record['SAM_displacement'])
                else:
                    used=len(list(folder.glob('*/packet_*.json')))
                    if used>=30:raise ValueError('approved 30-packet budget exhausted')
                    # Retraction may leave the local inverse chart. Contract
                    # the geometry step without evaluating any new PES packet.
                    for contraction in range(16):
                        try:
                            xyz=chart.geometry_at_displacement_angstrom(N@z)
                            break
                        except ValueError:
                            if last is None or contraction==15:raise
                            z=(z+last[0])/2
                    B=np.asarray(build_gic_b_matrix(local,coordinates_angstrom=xyz).rows)
                    J=np.linalg.solve(np.vstack((B,chart.rigid_constraint_rows)),np.vstack((N,np.zeros((6,4)))))
                    gx=(4*gradient(lambda a:pes(a.reshape(4,3)),xyz.ravel(),h=.001)
                        -gradient(lambda a:pes(a.reshape(4,3)),xyz.ravel(),h=.002))/3
                    g=J.T@gx/EH_KCAL*CM_PER_HARTREE
                    record=dict(iteration=iteration,SAM_displacement=z,coordinates_angstrom=xyz,
                        energy_hartree=pes.hartree(xyz),SAM_gradient_cm=g,
                        constraints_error=float(max(abs(constraints@(np.asarray(evaluate_gic_values(local,coordinates_angstrom=xyz))-initial)))),
                        SAM_gradient_max_hartree=float(max(abs(g))/CM_PER_HARTREE))
                    save(packet,record);record=json.loads(packet.read_text())
                g=np.asarray(record['SAM_gradient_cm']);history.append(record)
                if last is not None:
                    step=z-last[0];change=g-last[1];sy=step@change
                    if sy>1e-12:
                        R=np.eye(4)-np.outer(step,change)/sy
                        inverse=R@inverse@R.T+np.outer(step,step)/sy
                last=z.copy(),g.copy()
                if record['SAM_gradient_max_hartree']<=3e-5:break
                step=-inverse@g;step*=min(1.,.1/max(np.linalg.norm(N@step),1e-30));z=z+step
            result=dict(arc=arc,relative_angle_deg=angle,role='validation' if angle==120 else 'fit',
                final=history[-1],history=history,energy_gradient_packets=len(history),
                converged=history[-1]['SAM_gradient_max_hartree']<=3e-5)
            save(final,result);allrecords.append(result)
            save(folder/'acquisition.json',dict(plan=plan,records=allrecords,
                total_energy_gradient_packets=len(list(folder.glob('*/packet_*.json'))),
                all_relaxations_converged=all(r['converged'] for r in allrecords)))
            print(arc,angle,result['converged'],history[-1]['SAM_gradient_max_hartree'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();run(a.source,a.output,a.plan)
