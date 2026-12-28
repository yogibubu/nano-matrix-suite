"""Inspect correct-section SAM relaxation using the fitted scalar only."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import MASS,save,verified_host
import numpy as np
from scipy.optimize import minimize
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.evaluation import build_gic_b_matrix,evaluate_gic_values
from matrix_smith.eckart_chart import build_eckart_constrained_gic_chart
from oh_ch3oh_periodic_geometry import rotate


def run(output):
    verified_host();sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'owners'))
    from distance_angular_response import DistanceAngularResponse
    root=output/'soft_sam_control';d=read_gic_definition_from_xyzin(output/'saddle.xyzin')
    prior=json.loads((root/'qualification.json').read_text());reports=[]
    for arc in (0.,-1.):
        folder=root/f's{arc:+.2f}';model=DistanceAngularResponse.from_dict(json.loads((folder/'distance_response_model.json').read_text()))
        x=dict(np.load(output/'full_coordinate_audit'/f'cartesian_{arc:+.3f}.npz'))['xyz']
        N=np.array(next(r for r in prior['profiles'] if r['arc_A_sqrt_amu']==arc)['reference_SAM_basis'])
        K=np.array(next(r for r in prior['profiles'] if r['arc_A_sqrt_amu']==arc)['reference_SAM_stiffness_cm'])
        eig,U=np.linalg.eigh(K);W=(U/np.sqrt(eig))@U.T;N=N@W
        rows=[];previous=np.zeros(4)
        for degree in np.linspace(0,180,19):
            y=rotate(x,dict(axis=(0,2),moving=(3,),label='geometric angular section'),np.deg2rad(degree))
            chart=build_eckart_constrained_gic_chart(d,y,MASS,tolerance=2e-12)
            def fg(z):
                try:
                    xyz=chart.geometry_at_displacement_angstrom(N@z)
                    e,g,H=model.cartesian_jet(xyz)
                    B=np.array(build_gic_b_matrix(d,coordinates_angstrom=xyz).rows)
                    J=np.linalg.solve(np.vstack((B,chart.rigid_constraint_rows)),np.vstack((N,np.zeros((6,4)))))
                    return e,J.T@g
                except ValueError:
                    return 1e10+1e8*np.dot(z,z),2e8*z
            fit=minimize(fg,previous,jac=True,method='BFGS',options=dict(maxiter=100,gtol=1e-5))
            z=fit.x;xyz=chart.geometry_at_displacement_angstrom(N@z)
            delta=float(np.linalg.norm(np.repeat(np.sqrt(MASS),3)*(xyz-y).ravel()))
            q=np.array(evaluate_gic_values(d,coordinates_angstrom=xyz))
            row=dict(degree=degree,energy_cm=float(fit.fun),SAM_max_force_cm=float(max(abs(fit.jac))),
                mass_weighted_displacement_A_sqrt_amu=delta,primitive_values=q,geometry_angstrom=xyz,
                iterations=fit.nit,converged=bool(max(abs(fit.jac))<.1))
            rows.append(row);previous=z
            save(folder/'distance_relaxation.json',dict(arc_A_sqrt_amu=arc,rows=rows,source_evaluations=0))
            print(arc,degree,'energy',fit.fun,'force',max(abs(fit.jac)),'shift',delta,'angles',np.rad2deg(q[1:3]),flush=True)
            if min(q[1:3])<np.deg2rad(.1) or max(q[1:3])>np.deg2rad(179.9) or delta>.5:
                print('angular-chart boundary reached; one-dimensional adiabatic reduction not qualified',flush=True);break
        reports.append(dict(arc_A_sqrt_amu=arc,completed_angles=len(rows),all_converged=all(r['converged'] for r in rows)))
    save(root/'distance_relaxation_status.json',dict(profiles=reports,source_evaluations=0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
