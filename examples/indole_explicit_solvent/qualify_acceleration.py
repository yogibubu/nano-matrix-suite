"""Remote qualification of the existing MD map and its compiled/GPU execution."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import importlib
import inspect
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from matrix_mifune import RigidBodyState
from matrix_mifune.native_kernels import native_mifune_build_info
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR
from fixed_indole_water import FixedIndoleWater


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('prepared', type=Path)
    p.add_argument('parameters', type=Path)
    p.add_argument('reference_module', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--field-class',default='fixed_indole_water:FixedIndoleWater')
    p.add_argument('--backend', choices=['fmm', 'mps'], default='fmm')
    p.add_argument('--replicas', type=int, nargs='+', default=[1, 2, 3, 4])
    a = p.parse_args()
    module,name=a.field_class.split(':')
    field_class=getattr(importlib.import_module(module),name)
    host = platform.node()
    assert host == 'oracle.sns.it' or (platform.system() == 'Darwin' and platform.machine() == 'arm64' and 'Mac' in host)
    # Fixed before looking at individual GPU discrepancies; no gate is fitted.
    gates = dict(native_map_max_bohr=1.e-10, fp32_max_force_Eh_per_bohr=1.e-5,
                 fp32_energy_per_water_kcal_mol=1.e-3,
                 nve_range_kcal_mol_per_water=.010, nve_steps=200,
                 timestep_fs=.5, parity_steps=20)
    spec = importlib.util.spec_from_file_location('matrix_mifune._qualification_reference', a.reference_module)
    reference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)
    prep = json.loads((a.prepared / 'prepared.json').read_text())
    axes = np.array(prep['ellipsoid_semiaxes_angstrom'])
    parameters = json.loads(a.parameters.read_text());ncore=len(parameters['solute_atoms'])
    import matrix_mifune.rigid as owner
    import matrix_mifune.gpu as gpu
    import matrix_mifune.zaff_water as water_owner
    import matrix_zaff.nonbonded as nonbonded_owner
    sources = dict(water=sha(inspect.getsourcefile(water_owner)), nonbonded=sha(inspect.getsourcefile(nonbonded_owner)), rigid=sha(inspect.getsourcefile(owner)), gpu=sha(inspect.getsourcefile(gpu)),
                   evaluator=sha(inspect.getsourcefile(field_class)),
                   evaluator_base=sha(inspect.getsourcefile(FixedIndoleWater)),
                   extension=sha(Path(inspect.getsourcefile(owner)).with_name(
                       Path(sys.modules['matrix_mifune._mifune_native'].__file__).name)))
    result = dict(status='IN_PROGRESS', host=host, backend=a.backend, gates=gates,
                  prepared_sha256=sha(a.prepared/'prepared.json'),
                  parameters_sha256=sha(a.parameters), source_sha256=sources,
                  reference_rigid_sha256=sha(a.reference_module),
                  build=native_mifune_build_info(), replicas=[])
    a.output.parent.mkdir(exist_ok=True, parents=True)
    write(a.output, result)
    for replica in a.replicas:
        record = next(r for r in prep['replicas'] if r['replica'] == replica)
        state_path = a.prepared / f'replica_{replica}' / 'initial_state.json'
        assert sha(state_path) == record['initial_state_sha256']
        data = json.loads(state_path.read_text())
        initial = RigidBodyState.from_state_dict(data)
        n = len(initial.mobile_bodies)-1
        core = initial.atomic_coordinates_bohr()[:ncore].copy()
        def field(backend='fmm'):
            return field_class(parameters, axes, n, electrostatic_backend=backend)
        def propagator(module, nve=False):
            wall = module.RigidBodyEllipsoidalReflectingBoundary(np.zeros(3), axes*ANGSTROM_TO_BOHR, np.eye(3))
            if nve:
                from dataclasses import replace
                return replace(module.RigidBodyVelocityVerlet.from_femtoseconds(.5), reflecting_boundary=wall)
            return module.RigidBodyBAOABLangevin.from_femtoseconds(.5, 300., .001, .001,
                       initial_seed=record['seed'], reflecting_boundary=wall)
        # Compare with the preserved original module, not a second copy of the optimization.
        old = reference.RigidBodyState.from_state_dict(data)
        new = RigidBodyState.from_state_dict(data)
        old_it, new_it = propagator(reference), propagator(owner)
        old_f, new_f = field(), field()
        elapsed=[]
        for state, it, f in [(old, old_it, old_f), (new, new_it, new_f)]:
            start=time.monotonic()
            for _ in range(gates['parity_steps']): state, _ = it.step(state, f)
            elapsed.append(time.monotonic()-start)
            if it is old_it: old=state
            else: new=state
        errors=dict(coordinates=float(np.max(abs(old.atomic_coordinates_bohr()-new.atomic_coordinates_bohr()))),
                    velocities=float(np.max(abs(old.linear_velocities_bohr_per_atomic_time-new.linear_velocities_bohr_per_atomic_time))),
                    momenta=float(np.max(abs(old.angular_momenta_atomic-new.angular_momenta_atomic))))
        assert max(errors.values()) < gates['native_map_max_bohr'], errors
        assert old.rng_state == new.rng_state
        assert old_it.reflecting_boundary.collision_count == new_it.reflecting_boundary.collision_count
        rec=dict(replica=replica, water_count=n, initial_state_sha256=sha(state_path),
                 native_map_errors=errors, old_steps_per_second=gates['parity_steps']/elapsed[0],
                 compiled_steps_per_second=gates['parity_steps']/elapsed[1], nve=[])
        for backend in dict.fromkeys(['fmm', a.backend]):
            state=RigidBodyState.from_state_dict(data); it=propagator(owner, nve=True); f=field(backend)
            ref=field(); energies=[]; max_e=max_g=0.; start=time.monotonic()
            for i in range(gates['nve_steps']):
                state,d=it.step(state,f);energies.append(d.total_energy_hartree)
                np.testing.assert_array_equal(state.atomic_coordinates_bohr()[:ncore],core)
                assert np.max(np.linalg.norm(state.atomic_coordinates_bohr()[ncore:]/(axes*ANGSTROM_TO_BOHR),axis=1))<1.0000001
                if i in {0,99,199}:
                    x=state.atomic_coordinates_bohr();v=f.energy_gradient(x);r=ref.energy_gradient(x)
                    max_e=max(max_e,abs(v.energy_hartree-r.energy_hartree)*627.5094740631/n)
                    max_g=max(max_g,float(np.max(abs(v.gradient_hartree_per_bohr-r.gradient_hartree_per_bohr))))
            drift=float(np.ptp(energies)*627.5094740631/n)
            assert drift < gates['nve_range_kcal_mol_per_water'], (replica,backend,drift)
            assert max_e < gates['fp32_energy_per_water_kcal_mol']
            assert max_g < gates['fp32_max_force_Eh_per_bohr']
            rec['nve'].append(dict(backend=backend,energy_range_per_water_kcal_mol=drift,
                max_energy_error_per_water_kcal_mol=max_e,max_force_error_Eh_per_bohr=max_g,
                steps_per_second=gates['nve_steps']/(time.monotonic()-start)))
        # Exact restart of the stochastic stream, coordinates and forces.
        f=field(a.backend);it=propagator(owner);s=RigidBodyState.from_state_dict(data)
        for _ in range(10):s,_=it.step(s,f)
        saved=RigidBodyState.from_state_dict(json.loads(json.dumps(s.state_dict())))
        resumed=RigidBodyState.from_state_dict(saved.state_dict());f2=field(a.backend);it2=propagator(owner)
        for _ in range(10):s,_=it.step(s,f);resumed,_=it2.step(resumed,f2)
        np.testing.assert_array_equal(s.atomic_coordinates_bohr(),resumed.atomic_coordinates_bohr())
        np.testing.assert_array_equal(s.angular_momenta_atomic,resumed.angular_momenta_atomic)
        assert s.rng_state==resumed.rng_state
        rec.update(bitwise_stochastic_restart=True,fixed_solute=True,status='PASS')
        result['replicas'].append(rec);write(a.output,result);print(json.dumps(rec),flush=True)
    result['status']='PASS';write(a.output,result)


if __name__ == '__main__':main()
