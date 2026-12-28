"""Qualify the already acquired frozen angular cut on the full IRC section.

Only the initial packets are used: the later distance-constrained relaxations
are not IRC-transverse data. No source PES evaluator is instantiated. A
periodic transverse angular coordinate is not classified as a covalent rotor.
"""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import MASS, CM_PER_HARTREE, BOHR_ANG, save, verified_host
import numpy as np
from scipy.special import logsumexp
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.evaluation import build_gic_b_matrix, evaluate_gic_values
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows
from matrix_smith.frozen_gic_realization import frozen_gic_realization
from matrix_smith.curvilinear_hessian import curvilinear_hessian
from matrix_dvr.anchored_periodic_eg import fit_anchored_periodic_eg
from matrix_dvr.msr import periodic_rotor_levels_variable_inertia
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr
from oh_ch3oh_periodic_geometry import rotate,velocity
from acquire_oh_ch3oh_reduced_periodic import zero_j_moment


def qualify(output):
    verified_host();folder=output/'frozen_soft_cut';folder.mkdir(exist_ok=True)
    d=read_gic_definition_from_xyzin(output/'saddle.xyzin')
    data=json.loads((output/'torsion/acquisition.json').read_text())
    audit=json.loads((output/'full_coordinate_audit/audit.json').read_text())
    phase=[i for i,g in enumerate(d.gics) if g.family=='TORSION']
    if len(phase)!=1:raise ValueError('this benchmark needs one angular transverse coordinate')
    phase=phase[0];pids={p.identifier:p for p in d.primitives}
    terms=d.gics[phase].coefficients
    if len(terms)!=1 or abs(terms[0][1]-1)>1e-12:raise ValueError('a primitive phase is required')
    atoms=pids[terms[0][0]].atoms
    # This specifies the geometric angular cut, not a rotor classification.
    spec=dict(axis=(atoms[1]-1,atoms[2]-1),moving=(atoms[3]-1,),label='transverse angular section')
    T=np.array([150.,170.,200.,250.,300.,400.,600.]);beta=1.4387768775039338/T
    grid=np.linspace(0.,2*np.pi,2049);reports=[]
    for arc in (0.,-1.):
        packet=dict(np.load(output/'full_coordinate_audit'/f'cartesian_{arc:+.3f}.npz'))
        x=packet['xyz'];B=np.array(build_gic_b_matrix(d,coordinates_angstrom=x).rows)
        J=np.linalg.solve(np.vstack((B,eckart_rigid_constraint_rows(x,MASS))),np.vstack((np.eye(6),np.zeros((6,6)))))
        geometry=frozen_gic_realization(d,x,MASS,J,folder/'geometry')
        _,A,A2=geometry(np.zeros(6))
        H=curvilinear_hessian(packet['hessian'],A,packet['gradient'],second_back_transform=A2)
        reference=evaluate_gic_values(d,coordinates_angstrom=x)
        tangent_covector=np.array(next(r for r in audit['rows'] if r['arc_A_sqrt_amu']==arc)['IRC_constraint_covector'])
        # The audit uses a scaled orthonormal chart. Transform its covector
        # back into the original geometric GIC chart before testing samples.
        from run_benchmark import Provider,rigid_basis
        from audit_full_coordinates import QuadraticJet
        from scipy.linalg import null_space
        provider=Provider(QuadraticJet(x,float(packet['energy']),packet['gradient'],packet['hessian']),
            x,np.full(6,1000.),null_space(rigid_basis(x,MASS).T),'internal',d,masses=MASS)
        covector=np.linalg.solve(provider.K.T,tangent_covector)
        nodes={r['relative_angle_deg']:r['history'][0] for r in data['records'] if r['arc']==arc}
        errors=[]
        for angle,r in nodes.items():
            y=np.array(r['coordinates_angstrom']);q=np.array(evaluate_gic_values(d,coordinates_angstrom=y))-reference
            q[phase]=np.deg2rad(angle)
            errors.append(float(abs(covector@q)))
        if max(errors)>1e-9:raise ValueError('initial samples leave the correct IRC-transverse section')
        energy=np.array([0.,*((nodes[a]['energy_hartree']-float(packet['energy']))*CM_PER_HARTREE for a in (60,180))])
        model,fit=fit_anchored_periodic_eg(np.deg2rad([0,60,180]),energy,None,
            reference_energy_cm=0.,reference_torque_cm=0.,reference_curvature_cm=H[phase,phase]*CM_PER_HARTREE,
            reflection_even=True,fourier_degree=3)
        heldout=float(abs(model.evaluate(np.deg2rad(120))-(nodes[120]['energy_hartree']-float(packet['energy']))*CM_PER_HARTREE))
        if heldout>10:raise ValueError('fixed 120-degree energy gate failed')
        potential=model.evaluate(grid)
        inertia=np.array([zero_j_moment(rotate(x,spec,phi),velocity(rotate(x,spec,phi),spec).reshape(x.shape),MASS) for phi in grid])
        history=[];previous=None;converged=False
        for basis in (61,101,161,241,321):
            spectrum=periodic_rotor_levels_variable_inertia(grid,potential,inertia,basis_size=basis)
            levels=np.array(spectrum['levels_cm']);logq=logsumexp(-beta[:,None]*levels,axis=1)
            if previous is not None:
                dq=float(max(abs(np.expm1(logq-previous[0]))));de=float(max(abs(levels[:10]-previous[1][:10])))
                history.append(dict(basis_size=basis,max_partition_relative_change=dq,first_ten_levels_change_cm=de))
                if dq<.001 and de<.1:converged=True;break
            previous=logq,levels
        if not converged:raise ValueError('analytic DVR basis convergence failed')
        # Independent shared kinetic representation: flat-measure operator
        # with its geometric scalar, rather than normalized angular arclength.
        phi=np.arange(192)*2*np.pi/192
        ix=np.array([zero_j_moment(rotate(x,spec,t),velocity(rotate(x,spec,t),spec).reshape(x.shape),MASS)/BOHR_ANG**2 for t in phi])
        independent=solve_periodic_torsion_dvr(model.evaluate(phi),ix,level_count=10).energies_cm
        cross=float(max(abs(levels[:10]-independent)))
        report=dict(arc_A_sqrt_amu=arc,model=model.to_dict(),fit=fit,
            held_out_angle_deg=120,held_out_error_cm=heldout,
            initial_packets_only=True,incorrect_relaxed_packets_used=False,
            maximum_IRC_section_residual=max(errors),reference_angular_curvature_cm=float(H[phase,phase]*CM_PER_HARTREE),
            inertia_range_amu_A2=[float(min(inertia)),float(max(inertia))],
            DVR_ground_energy_cm=float(levels[0]),DVR_first_ten_levels_cm=levels[:10],
            basis_convergence=history,independent_kinetic_max_difference_cm=cross,
            status='qualified_frozen_transverse_cut' if cross<=.1 else 'kinetic_crosscheck_failed',
            scope='conditional angular spectrum with the other four transverse coordinates fixed; SAM coupling not yet qualified')
        np.savez_compressed(folder/f'spectrum_{arc:+.2f}.npz',levels_cm=levels,
            temperatures_K=T,log_partition=logq,angles_radian=grid,potential_cm=potential,inertia_amu_A2=inertia)
        reports.append(report);save(folder/'qualification.json',dict(profiles=reports,
            new_PES_evaluations=0,new_source_configurations=0,physical_covalent_rotor_assumed=False,
            full_transverse_dimension=5,full_internal_dimension=6,molecular_rates_qualified=False))
        print(arc,'held-out',heldout,'ground',levels[0],'crosscheck',cross,report['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    qualify(p.parse_args().output)
