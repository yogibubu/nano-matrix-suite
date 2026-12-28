"""Prepare dense spherical-parent solvent, cavity and rigid ellipsoid state."""
import argparse,hashlib,json,math,platform
from dataclasses import replace
from pathlib import Path
import numpy as np
from matrix_architect.solvated_ellipsoid import build_solvated_ellipsoid,_radius
from matrix_architect.solvent_shell import _build_tip3p_fb_ice_at_parent_density,IceShellSpecification
from matrix_mifune import RigidBodyState,AMU_TO_ELECTRON_MASS,KB_HARTREE_PER_KELVIN,quaternion_rotation_matrix
from matrix_zaff.tip3p_fb import tip3p_fb_parameters,ANGSTROM_TO_BOHR
from matrix_oracle.api import analyze_structure
from matrix_gui.owner_engines.simulation_boundary import resolve_boundary_contract
from matrix_epoc.boundary import ANGSTROM_TO_BOHR as BOUNDARY_ANGSTROM_TO_BOHR

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(path,data):
    p=Path(path);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');t.replace(p)

def main():
    p=argparse.ArgumentParser();p.add_argument('geometry',type=Path);p.add_argument('parameters',type=Path);p.add_argument('output',type=Path);p.add_argument('--shells',type=int,default=2);p.add_argument('--packing-attempts',type=int,default=6);p.add_argument('--density-correction',choices=['multiplicative','bisection'],default='multiplicative');a=p.parse_args()
    assert platform.node()=='oracle.sns.it';a.output.mkdir(exist_ok=True,parents=True)
    if (a.output/'prepared.json').exists():return
    rows=[s.split() for s in a.geometry.read_text().splitlines()[2:] if s.strip()];elements=[r[0] for r in rows];ncore=len(elements);xyz=np.array([[float(x) for x in r[1:4]] for r in rows]);param=json.loads(a.parameters.read_text());assert elements==[s['element'] for s in param['solute_atoms']]
    perception=analyze_structure(a.geometry,a.output/'indole.xyzin',bond_order_model='integer-connectivity',population_method='auto',cartesian_symmetrization='inspect')
    water=tip3p_fb_parameters();ref=water.reference_geometry_bohr()/ANGSTROM_TO_BOHR
    solvent_xyz=a.output/'tip3p_fb.xyz';solvent_xyz.write_text('3\nNative rigid TIP3P-FB\n'+''.join(f'{e} {r[0]:.14f} {r[1]:.14f} {r[2]:.14f}\n' for e,r in zip(['O','H','H'],ref)))
    boundary=resolve_boundary_contract(dict(kind='ellipsoid',solvent_shell_count=a.shells,end_clearance_angstrom=1.,packing_seed=61453),[dict(role='solute',count=1,xyz_path=str(a.geometry.resolve())),dict(role='solvent',count=1,xyz_path=str(solvent_xyz.resolve()))],'MOLECULAR_DYNAMICS')
    atomic_json(a.output/'keymaker_boundary.json',boundary)
    # Reuse the canonical spherical-parent construction for the immutable pose
    # and cavity. Dense waters come from the existing ice-lattice owner, at a
    # Jacobian-adjusted parent density before centre-only affine deformation.
    geometry=build_solvated_ellipsoid(elements,xyz,['O','H','H'],ref,solvent_count=1,shell_count=a.shells,end_clearance_angstrom=1.,seed=61453)
    np.testing.assert_allclose(geometry.semiaxes_angstrom,np.array(boundary['semiaxes_bohr'])/BOUNDARY_ANGSTROM_TO_BOHR,atol=1e-12,rtol=0)
    axes=geometry.semiaxes_angstrom;radius=geometry.parent_sphere_radius_angstrom;core=geometry.solute_coordinates_angstrom;volume=4*math.pi*np.prod(axes)/3;rho=.995/18.01528*6.02214076e23/1e24;target=round(rho*volume)
    masses=np.array([15.99943,1.007947,1.007947]);radii=np.array([_radius(e) for e in elements]);wr=np.array([_radius(e) for e in ['O','H','H']]);records=[]
    for replica,seed in enumerate([61453,61454,61455,61456],1):
        directory=a.output/f'replica_{replica}';directory.mkdir(exist_ok=True)
        if (directory/'preparation.json').exists():
            prior=json.loads((directory/'preparation.json').read_text());assert prior['seed']==seed;assert sha(directory/'initial_state.json')==prior['initial_state_sha256']
            restored=RigidBodyState.from_state_dict(json.loads((directory/'initial_state.json').read_text()));np.testing.assert_allclose(restored.atomic_coordinates_bohr()[:ncore],core*ANGSTROM_TO_BOHR,atol=1e-12,rtol=0)
            assert np.max(np.linalg.norm(restored.atomic_coordinates_bohr()[ncore:]/(axes*ANGSTROM_TO_BOHR),axis=1))<.99900001
            records.append(dict(replica=replica,seed=seed,water_count=prior['water_count'],initial_state_sha256=prior['initial_state_sha256']));continue
        density=rho*np.prod(axes)/radius**3;history=[]
        if (directory/'fill_history.json').exists():
            history=json.loads((directory/'fill_history.json').read_text());last=history[-1];density=last['parent_density']*target/last['count']
        def next_density(history):
            last=history[-1]
            if a.density_correction=='bisection':
                lower=[r['parent_density'] for r in history if r['count']<target]
                upper=[r['parent_density'] for r in history if r['count']>target]
                if lower and upper and max(lower)<min(upper):return (max(lower)+min(upper))/2
            return last['parent_density']*target/last['count']
        if history:density=next_density(history)
        for trial in range(len(history)+1,a.packing_attempts+1):
            spec=IceShellSpecification(target_number_density_angstrom3=density,seed=seed,density_compensation_max_iterations=a.packing_attempts)
            parent_volume=4*math.pi*radius**3/3
            parent=_build_tip3p_fb_ice_at_parent_density((),np.empty((0,3)),np.full(3,radius),'sphere',np.eye(3),np.zeros(3),spec,density,max(5,round(density*parent_volume)),parent_volume);kept=[]
            for w in parent.water_coordinates_angstrom:
                before=np.linalg.norm(w[:,None,:]-core[None,:,:],axis=2)
                if np.any(before<.92*(wr[:,None]+radii[None,:])):continue
                center=np.sum(w*masses[:,None],axis=0)/masses.sum();mapped=w-center+center*(axes/radius)
                if np.max(np.linalg.norm(mapped/axes,axis=1))>=.999:continue
                after=np.linalg.norm(mapped[:,None,:]-core[None,:,:],axis=2)
                if np.any(after<.92*(wr[:,None]+radii[None,:])):continue
                kept.append(mapped)
            history.append(dict(trial=trial,parent_density=density,count=len(kept),target=target));atomic_json(directory/'fill_history.json',history)
            if abs(len(kept)-target)<=max(1,math.ceil(.01*target)):break
            if not kept:raise RuntimeError('Empty solvent cavity')
            density=next_density(history)
        else:raise RuntimeError('Dense spherical-parent fill did not meet fixed 1% criterion')
        waters=np.asarray(kept);n=len(waters);qmass=np.array([14.0067 if e=='N' else 12.0107 if e=='C' else 1.007947 for e in elements])*AMU_TO_ELECTRON_MASS
        state=RigidBodyState.from_body_geometries([core*ANGSTROM_TO_BOHR]+list(waters*ANGSTROM_TO_BOHR),[qmass]+[masses*AMU_TO_ELECTRON_MASS]*n,mobile_bodies=np.r_[False,np.ones(n,bool)])
        rng=np.random.default_rng(seed);v=np.zeros((n+1,3));v[1:]=rng.normal(size=(n,3))*np.sqrt(KB_HARTREE_PER_KELVIN*300/state.topology.body_masses_electron[1:])[:,None];mom=np.zeros_like(v)
        for i in range(1,n+1):mom[i]=quaternion_rotation_matrix(state.quaternions[i])@(rng.normal(size=3)*np.sqrt(state.topology.body_inertia_electron_bohr2[i]*KB_HARTREE_PER_KELVIN*300))
        state=replace(state,linear_velocities_bohr_per_atomic_time=v,angular_momenta_atomic=mom,rng_state=rng.bit_generator.state,rng_stream=seed)
        atomic_json(directory/'initial_state.json',state.state_dict());atomic_json(directory/'preparation.json',dict(seed=seed,water_count=n,fill_history=history,geometric_density_g_cm3=n/rho/volume*.995,initial_state_sha256=sha(directory/'initial_state.json')))
        records.append(dict(replica=replica,seed=seed,water_count=n,initial_state_sha256=sha(directory/'initial_state.json')))
    result=dict(status='PREPARED_NOT_EQUILIBRATED',host=platform.node(),geometry_sha256=sha(a.geometry),parameters_sha256=sha(a.parameters),preparation_driver_sha256=sha(__file__),perception=perception.to_dict(),ellipsoid_semiaxes_angstrom=axes.tolist(),parent_sphere_radius_angstrom=radius,canonical_rotation=geometry.canonical_rotation.tolist(),canonical_origin_angstrom=geometry.canonical_origin_angstrom.tolist(),solute_atom_count=ncore,water_model='TIP3P-FB',solute_policy='fixed',packing='Dense spherical ice parent; whole-molecule cavity; centre-only affine deformation and clipping',density_volume_basis='geometric ellipsoid, matching native spherical GLOB reference',replicas=records)
    result.update(parent_density_policy='assigned spherical parent; compensation only on final ellipsoid',packing_attempts=a.packing_attempts,density_correction=a.density_correction,keymaker_protocol_id='solution-md-fixed-solute-ellipsoid.v1',solvent_shell_count=a.shells,keymaker_boundary_sha256=sha(a.output/'keymaker_boundary.json'))
    atomic_json(a.output/'prepared.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
