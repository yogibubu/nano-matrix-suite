"""Approved six-gradient/two-energy SAM control on the full IRC section."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import (NN1,MASS,EH_KCAL,CM_PER_HARTREE,gradient,save,verified_host,
    Provider,rigid_basis)
from audit_full_coordinates import QuadraticJet
import numpy as np
from scipy.linalg import null_space
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.evaluation import build_gic_b_matrix
from matrix_smith.eckart_chart import build_eckart_constrained_gic_chart,eckart_rigid_constraint_rows
from matrix_smith.frozen_gic_realization import frozen_gic_realization
from matrix_smith.curvilinear_hessian import curvilinear_hessian
from matrix_trinity.periodic_sam_force import periodic_force_features,fit_periodic_sam_force
from matrix_dvr.anchored_periodic_eg import AnchoredPeriodicEG


def run(source,output,planpath):
    verified_host();plan=json.loads(planpath.read_text())
    if (plan['status']!='approved_by_user' or plan['maximum_additional_energy_gradient_packets']!=6
            or plan['maximum_additional_scalar_energy_packets']!=2
            or plan['maximum_probe_displacement_A_sqrt_amu']!=.1
            or plan['existing_angles_deg']!=[60,120,180]):
        raise ValueError('the approved six-gradient/two-energy plan is required')
    root=output/'soft_sam_control';root.mkdir(exist_ok=True)
    pes=NN1(source,output/'build');d=read_gic_definition_from_xyzin(output/'saddle.xyzin')
    initial=json.loads((output/'torsion/acquisition.json').read_text())
    audit=json.loads((output/'full_coordinate_audit/audit.json').read_text())
    cuts=json.loads((output/'frozen_soft_cut/qualification.json').read_text())
    phase=[i for i,g in enumerate(d.gics) if g.family=='TORSION'][0]
    reports=[];phi=np.deg2rad([0,60,120,180]);grid=np.linspace(0,2*np.pi,513)
    for arc in (0.,-1.):
        directory=root/f's{arc:+.2f}';directory.mkdir(exist_ok=True)
        packet=dict(np.load(output/'full_coordinate_audit'/f'cartesian_{arc:+.3f}.npz'))
        x=packet['xyz'];B=np.array(build_gic_b_matrix(d,coordinates_angstrom=x).rows)
        J=np.linalg.solve(np.vstack((B,eckart_rigid_constraint_rows(x,MASS))),np.vstack((np.eye(6),np.zeros((6,6)))))
        geo=frozen_gic_realization(d,x,MASS,J,directory/'geometry');_,A,A2=geo(np.zeros(6))
        H=curvilinear_hessian(packet['hessian'],A,packet['gradient'],second_back_transform=A2)*CM_PER_HARTREE
        provider=Provider(QuadraticJet(x,float(packet['energy']),packet['gradient'],packet['hessian']),
            x,np.full(6,1000.),null_space(rigid_basis(x,MASS).T),'internal',d,masses=MASS)
        c_scaled=np.array(next(r for r in audit['rows'] if r['arc_A_sqrt_amu']==arc)['IRC_constraint_covector'])
        c=np.linalg.solve(provider.K.T,c_scaled);axis=np.eye(6)[phase]
        N=null_space(np.vstack((c,axis)));K=N.T@H@N
        if min(np.linalg.eigvalsh(K))<=0:raise ValueError('positive four-SAM stiffness required')
        forces=[N.T@J.T@packet['gradient']*CM_PER_HARTREE];nodes={}
        for angle in (60,120,180):
            raw=next(r for r in initial['records'] if r['arc']==arc and r['relative_angle_deg']==angle)['history'][0]
            y=np.array(raw['coordinates_angstrom']);cache=directory/f'gradient_{angle}.json'
            if not cache.exists():
                if len(list(root.glob('*/gradient_*.json')))>=6:raise ValueError('approved six-gradient budget exhausted')
                g=(4*gradient(lambda z:pes(z.reshape(4,3)),y.ravel(),h=.001)
                    -gradient(lambda z:pes(z.reshape(4,3)),y.ravel(),h=.002))/3/EH_KCAL
                save(cache,dict(coordinates_angstrom=y,gradient_hartree_per_A=g,
                    source_energy_hartree=raw['energy_hartree'],source_sha256=pes.hashes))
            measured=json.loads(cache.read_text())
            if measured['source_sha256']!=pes.hashes:raise ValueError('cached gradient PES identity differs')
            chart=build_eckart_constrained_gic_chart(d,y,MASS,tolerance=2e-12)
            by=np.array(build_gic_b_matrix(d,coordinates_angstrom=y).rows)
            Jy=np.linalg.solve(np.vstack((by,chart.rigid_constraint_rows)),np.vstack((np.eye(6),np.zeros((6,6)))))
            F=N.T@Jy.T@np.array(measured['gradient_hartree_per_A'])*CM_PER_HARTREE
            forces.append(F);nodes[angle]=(y,chart,Jy)
        forces=np.array(forces)
        cut=next(r for r in cuts['profiles'] if r['arc_A_sqrt_amu']==arc)
        potential=AnchoredPeriodicEG.from_dict(cut['model'])
        def features(q):
            return periodic_force_features(q,potential.evaluate(q),potential.evaluate(q,derivative=1),
                origin=0.,origin_gradient=0.,origin_curvature=cut['reference_angular_curvature_cm'],denominator_b=0.)
        feat,response=features(phi)
        force_model=fit_periodic_sam_force(feat,response,forces,
            reference_mixed_hessian=N.T@H@axis,training_indices=[0,1,3])
        predicted=force_model.evaluate(feat,response);force_error=predicted[2]-forces[2]
        predicted_shift=-np.linalg.solve(K,predicted[2]);y,chart,Jy=nodes[120]
        norm=float(np.linalg.norm(np.repeat(np.sqrt(MASS),3)*(Jy@N@predicted_shift)))
        delta=predicted_shift*min(1.,.1/max(norm,1e-30))
        for attempt in range(16):
            try:probe=chart.geometry_at_displacement_angstrom(N@delta)
            except ValueError:delta*=.5;continue
            physical=float(np.linalg.norm(np.repeat(np.sqrt(MASS),3)*(probe-y).ravel()))
            if physical<=.1+1e-12:break
            delta*=.1/physical*.999
        else:raise ValueError('probe geometry cannot meet fixed displacement bound')
        probe_path=directory/'probe_energy.json'
        if probe_path.exists():
            probe_packet=json.loads(probe_path.read_text())
            if not np.allclose(probe_packet['coordinates_angstrom'],probe,rtol=0,atol=1e-10):
                raise ValueError('probe changed after source acquisition')
        else:
            if len(list(root.glob('*/probe_energy.json')))>=2:raise ValueError('approved two-energy budget exhausted')
            probe_packet=dict(coordinates_angstrom=probe,energy_hartree=pes.hartree(probe),source_sha256=pes.hashes)
            save(probe_path,probe_packet)
        model_energy=float(packet['energy'])+(potential.evaluate(phi[2])+predicted[2]@delta+.5*delta@K@delta)/CM_PER_HARTREE
        error=abs(model_energy-probe_packet['energy_hartree'])*CM_PER_HARTREE
        fg,pg=features(grid);F=force_model.evaluate(fg,pg);relax=-np.linalg.solve(K,F.T).T
        correction=-.5*np.einsum('bi,ij,bj->b',F,np.linalg.inv(K),F)
        displacement=np.linalg.norm((np.repeat(np.sqrt(MASS),3)[:,None]*(J@N))@relax.T,axis=0)
        report=dict(arc_A_sqrt_amu=arc,reference_SAM_stiffness_cm=K,reference_SAM_basis=N,
            force_model=dict(reference_force=force_model.reference_force,
                reference_mixed_hessian=force_model.reference_mixed_hessian,
                amplitude_shape_response=force_model.amplitude_shape_response),
            held_out_force_residual_energy_cm=float(.5*force_error@np.linalg.solve(K,force_error)),
            held_out_probe_energy_error_cm=float(error),probe_displacement_A_sqrt_amu=physical,
            maximum_predicted_SAM_displacement_A_sqrt_amu=float(max(displacement)),
            maximum_adiabatic_lowering_cm=float(-min(correction)),
            probe_gate_passed=bool(error<=10.),all_angles_inside_probe_displacement=bool(max(displacement)<=.1),
            held_out_120_used_for_fit=False)
        np.savez_compressed(directory/'periodic_force_model.npz',phi=grid,forces_cm=F,
            correction_cm=correction,SAM_displacement=relax,reference_stiffness_cm=K)
        reports.append(report);save(root/'qualification.json',dict(plan=plan,profiles=reports,
            acquired_gradients=len(list(root.glob('*/gradient_*.json'))),
            acquired_probe_energies=len(list(root.glob('*/probe_energy.json'))),molecular_rates_qualified=False))
        print(arc,'probe error',error,'max SAM shift',max(displacement),'lowering',-min(correction),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();run(a.source,a.output,a.plan)
