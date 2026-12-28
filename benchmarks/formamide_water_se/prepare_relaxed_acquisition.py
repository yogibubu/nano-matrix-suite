"""Freeze a finite constrained-minimum acquisition, without launching QM.

The measured one-LAM geometries supply starting structures. Four physical
torsions are fixed; all other geometry coordinates are optimized. Source
geometries and validation roles are fixed before electronic acquisition.
"""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np

ROOT=Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Remote geometry preparation only')
    destination=Path(os.environ['IA_RELAXED_PLAN_OUTPUT'])
    destination.mkdir(parents=True,exist_ok=True)
    chart_file=ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json'
    path=base.RetainedBathInternalTreeChart.from_dict(json.loads(chart_file.read_text())).path
    archive=ROOT/'one_lam_path_and_hessians.npz';old=np.load(archive)
    natural=np.array([path.tree.values(x) for x in old['geometry_knots_A']])
    angles=np.angle(np.exp(1j*(natural[:,path.active_indices]-path.reference_values[path.active_indices])))
    specifications=[]
    for water in (45.,80.):
        for axis in range(3):
            for sign in (-1.,1.):
                q=np.zeros(4);q[axis]=sign*18.;q[3]=water
                specifications.append((q,'training'))
    specifications.extend([(np.array([0.,0.,0.,80.]),'training'),
        (np.array([0.,0.,0.,105.]),'training'),
        (np.array([12.,-10.,14.,60.]),'held_out'),
        (np.array([-14.,-12.,10.,95.]),'held_out')])
    primitives=[path.tree.primitives[i] for i in path.active_indices]
    if any(p.kind!='dihedral' for p in primitives):
        raise ValueError('This acquisition declares four dihedral constraints')
    constraints=[dict(kind='dihedral',atoms_zero_based=list(p.atoms),
        reference_radian=float(path.reference_values[i])) for p,i in zip(primitives,path.active_indices)]
    points=[]
    for index,(degrees,role) in enumerate(specifications):
        q=np.radians(degrees);nearest=int(np.argmin(abs(np.angle(np.exp(1j*(angles[:,3]-q[3]))))))
        values=natural[nearest].copy()
        values[path.active_indices]=path.reference_values[path.active_indices]+q
        x=path.tree.geometry(values)
        reproduced=np.angle(np.exp(1j*(path.tree.values(x)[path.active_indices]-path.reference_values[path.active_indices])))
        if np.max(abs(np.angle(np.exp(1j*(reproduced-q)))))>1e-10:
            raise ValueError('Constraint geometry reconstruction changed the target')
        distances=np.linalg.norm(x[:,None]-x[None,:],axis=2)+np.eye(len(x))*1e6
        if distances.min()<.65:
            raise ValueError('Invalid collision in acquisition starting geometry')
        points.append(dict(id=f'r{index:03d}',role=role,q_radian=q.tolist(),
            q_degrees=degrees.tolist(),geometry_angstrom=x.tolist(),
            initial_path_knot=nearest,minimum_pair_distance_angstrom=float(distances.min())))
    plan=dict(schema='matrix.gaussian.finite_constrained_acquisition.v1',
        protocol_id='dvr-sparse-analytic-fit.v1',
        authorization='User, 26 October 2026: "procedi con quello che serve" and "se servono altri punti falli pure"',
        reason='Acquire true constrained transverse minima and local Hessians instead of extrapolating their positions from frozen-geometry quadratic Taylor models.',
        total_points=16,training_points=14,held_out_points=2,points=points,
        atoms=['C','O','N','H','H','H','H','O','H'],atomic_numbers=[6,8,7,1,1,1,1,8,1],
        charge=0,multiplicity=1,constraints=constraints,
        method_route='#p revdsdpbep86d3/Gen 5D 7F SCF=(Conver=10) Integral=SuperFineGrid Opt=(ModRedundant,MaxCycles=120,MaxStep=10) Freq=NoRaman',
        basis_filename='jun-cc-pVTZ.gbs',workers=4,cores_per_job=12,memory_GB_per_job=24,
        allowed_hostnames=['oracle.sns.it'],gdv_directory='/home/enzo/gaussian_versions/gdv.j32/gdv',
        properties=['energy','Cartesian_gradient','Cartesian_Hessian','dipole','dipole_derivatives'],
        optimization='Freeze only the four declared torsions, release all other atoms and internal parameters; retain finite final gradient for coordinate-covariant stationary-point checks.',
        reference='Same planar parent as previous acquisition; no change to electronic level or isotope policy.',
        isotope_policy='One electronic acquisition for the parent only; complete field transformation and mass-specific nuclear problems for isotopologues.',
        old_electronic_holdouts_remain_excluded=True,
        acquisition_policy='Exactly this finite plan; no automatic additional points, electronic midpoints, grid refinement or completed-job reruns.',
        dense_grid_policy='Evaluate the subsequently qualified analytic function only.',
        backup_policy='Copy each finished fchk, checkpoint, log and property payload to the laptop as it completes.',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (chart_file,archive,ROOT/'reference.fchk')})
    serialized=json.dumps(plan,indent=2)+'\n';target=destination/'acquisition_plan.json'
    if target.exists() and target.read_text()!=serialized:
        raise ValueError('Frozen relaxed acquisition plan already exists and differs')
    target.write_text(serialized)
    (destination/'plan_sha256.txt').write_text(hashlib.sha256(serialized.encode()).hexdigest()+'\n')
    print(json.dumps(dict(plan=str(target),budget=16,training=14,held_out=2,
        torsions=constraints,degree_targets=[p['q_degrees'] for p in points])),flush=True)


if __name__=='__main__':main()
