"""Audit the closed angular acquisition without calling the NN1 potential."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import (verified_host,save,definition,MASS,CM_PER_HARTREE)
import numpy as np
from scipy.linalg import null_space
from matrix_smith.evaluation import build_gic_b_matrix
from matrix_dvr.anchored_periodic_eg import fit_anchored_periodic_eg
from reduced_molecular_models import KANG


def run(output):
    verified_host()
    folder=output/'torsion'; acquisition=json.loads((folder/'acquisition.json').read_text())
    stationary=json.loads((output/'stationary.json').read_text())
    d=definition(np.array(stationary['coordinates_angstrom']),output)
    phase=[i for i,g in enumerate(d.gics) if g.family=='TORSION'][0]
    reactive=[i for i,g in enumerate(d.gics) if 'TSRe' in g.name]
    constraints=np.zeros((2,6));constraints[0,reactive]=[1.,-1.];constraints[1,phase]=1.
    N=null_space(constraints);rows=[]
    for arc in (0.,-1.):
        field=dict(np.load(output/'path_sam'/f'node_{arc:+.5f}.npz'))
        B=np.array(build_gic_b_matrix(d,coordinates_angstrom=field['coordinates_angstrom']).rows)
        L=field['vectors']/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/field['geometric_frequencies_cm'])
        A=np.linalg.pinv(B@L)@N;stiffness=A.T@field['hessian']@A
        records=[r for r in acquisition['records'] if r['arc']==arc]
        residuals=[]
        for r in records:
            g=np.array(r['final']['SAM_gradient_cm'])
            residuals.append(dict(relative_angle_deg=r['relative_angle_deg'],
                frozen_SAM_quadratic_residual_energy_cm=float(.5*g@np.linalg.solve(stiffness,g)),
                maximum_constraint_error=r['final']['constraints_error'],converged=r['converged']))
        row=dict(arc=arc,relaxation_controls=residuals,
            residual_energy_scope='diagnostic frozen-stiffness estimate, not an error bound')
        if arc==0.:
            full=dict(np.load(output/'saddle_field.npz'));f=full['frequencies_cm']
            Bs=np.array(build_gic_b_matrix(d,coordinates_angstrom=full['coordinates_angstrom']).rows)
            Ls=full['vectors']/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/abs(f))
            q=np.linalg.inv(Bs@Ls)[:,phase]
            curvature=float(q@full['hessian']@q)
            lookup={r['relative_angle_deg']:r for r in records}
            e0=stationary['saddle_energy_hartree']
            energy=np.array([0.,*(lookup[a]['final']['energy_hartree']-e0 for a in (60,180))])*CM_PER_HARTREE
            model,audit=fit_anchored_periodic_eg(np.deg2rad([0,60,180]),energy,None,
                reference_energy_cm=0.,reference_torque_cm=0.,reference_curvature_cm=curvature,
                fourier_degree=3,reflection_even=True)
            validation=float(abs(model.evaluate(np.deg2rad(120))-
                (lookup[120]['final']['energy_hartree']-e0)*CM_PER_HARTREE))
            row.update(reference_curvature_cm_per_rad2=curvature,fit_audit=audit,
                held_out_angle_deg=120,held_out_error_cm=validation,model=model.to_dict(),
                independent_energy_gate_passed=validation<=10.)
        rows.append(row)
    result=dict(status='not_qualified_for_molecular_rates',
        reason='Five of six SAM relaxations do not meet the fixed convergence gate.',
        profiles=rows,total_energy_gradient_packets=acquisition['total_energy_gradient_packets'],
        maximum_energy_gradient_packets=30,new_PES_calls=0,new_Hessians=0,
        held_out_data_used_in_fit=False,additional_automatic_configurations=0,
        DVR_spectrum_certified=False,molecular_rates_certified=False)
    save(folder/'qualification.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
